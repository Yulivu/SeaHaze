from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from seahaze.constants import PATCHKV_LAMBDA0
from seahaze.estimator import EstimatorMemory, memory_tilde, solve_layer
from seahaze.schema import Message, PatchReference, PatchResult, PatchStats


class _AbortLayer(torch.nn.Module):
    pass


class StopAfterLayer(RuntimeError):
    pass


def transformer_layers(model) -> list[torch.nn.Module]:
    candidates = (
        (model, "model", "layers"),
        (model, "model", "model", "layers"),
        (model, "transformer", "h"),
    )
    for root, *path in candidates:
        value: Any = root
        try:
            for name in path:
                value = getattr(value, name)
        except AttributeError:
            continue
        if isinstance(value, (torch.nn.ModuleList, list, tuple)):
            return list(value)
    raise TypeError("Could not locate transformer layers on model")


def _hidden_state(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    hidden = getattr(output, "last_hidden_state", None)
    if isinstance(hidden, torch.Tensor):
        return hidden
    raise TypeError(f"Unsupported layer output type: {type(output)!r}")


def _synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Patcher:
    def __init__(self, model):
        self.model = model
        self.layers = transformer_layers(model)
        self.patches: dict[int, torch.Tensor] = {}
        self.handles: list[Any] = []
        self._install()

    def _install(self) -> None:
        for layer_index, layer in enumerate(self.layers):
            self.handles.append(layer.mlp.down_proj.register_forward_hook(self._down_hook(layer_index)))

    def _down_hook(self, layer_index: int):
        def hook(module, inputs, output):
            correction = self.patches.get(layer_index)
            if correction is None:
                return output
            hidden = inputs[0]
            correction = correction.to(device=hidden.device)
            return output + (hidden.float() @ correction.T).to(output.dtype)

        return hook

    def set_patch(self, layer: int, patch: torch.Tensor | None) -> None:
        if patch is None:
            self.patches.pop(layer, None)
            return
        if patch.ndim != 2:
            raise ValueError("patch must be a matrix")
        self.patches[layer] = patch.to(device=self.model.device, dtype=torch.float32)

    def add_patch(self, layer: int, delta: torch.Tensor) -> None:
        current = self.patches.get(layer)
        value = delta.to(device=self.model.device, dtype=torch.float32)
        self.patches[layer] = value if current is None else (current + value)

    def clear(self) -> None:
        self.patches.clear()

    def bytes_used(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.patches.values())

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.patches.clear()

    def __enter__(self) -> Patcher:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@dataclass
class LayerCapture:
    keys: torch.Tensor
    outputs: torch.Tensor


@contextlib.contextmanager
def patcher_for(model):
    patcher = Patcher(model)
    try:
        yield patcher
    finally:
        patcher.close()


def _capture_layers(
    model,
    input_ids: torch.Tensor,
    *,
    target_layer: int | None = None,
    capture_all: bool = False,
    capture_keys: bool = True,
) -> dict[int, LayerCapture]:
    layers = transformer_layers(model)
    keys: dict[int, torch.Tensor] = {}
    outputs: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    if target_layer is not None and not 0 <= target_layer < len(layers):
        raise IndexError("target layer out of range")

    def key_hook(layer_index: int):
        def hook(module, inputs):
            if capture_keys and (capture_all or layer_index == target_layer):
                keys[layer_index] = inputs[0].detach()

        return hook

    def output_hook(layer_index: int):
        def hook(module, inputs, output):
            if capture_all or layer_index == target_layer:
                outputs[layer_index] = _hidden_state(output).detach()
            if target_layer is not None and layer_index == target_layer:
                raise StopAfterLayer

        return hook

    for layer_index, layer in enumerate(layers):
        if target_layer is not None and layer_index > target_layer and not capture_all:
            break
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(key_hook(layer_index)))
        handles.append(layer.register_forward_hook(output_hook(layer_index)))
    try:
        with torch.inference_mode():
            try:
                model(input_ids=input_ids, use_cache=False)
            except StopAfterLayer:
                pass
    finally:
        for handle in handles:
            handle.remove()
    return {
        layer_index: LayerCapture(
            keys.get(layer_index),
            outputs[layer_index],
        )
        for layer_index in outputs
        if layer_index in keys or not capture_keys
    }


def tokenize_reference_pair(
    tokenizer,
    teacher_messages: Sequence[Message],
    student_messages: Sequence[Message],
    suffix_text: str,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    def prefix_tokens(messages: Sequence[Message]) -> list[int]:
        rendered = tokenizer.apply_chat_template(
            [message.as_chat() for message in messages],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tokenizer(rendered, add_special_tokens=False).input_ids

    teacher_prefix = prefix_tokens(teacher_messages)
    student_prefix = prefix_tokens(student_messages)
    suffix_ids = tokenizer(suffix_text, add_special_tokens=False).input_ids
    if not suffix_ids:
        raise ValueError("Reference suffix tokenized to empty")
    teacher_ids = torch.tensor([teacher_prefix + suffix_ids], dtype=torch.long, device=device)
    student_ids = torch.tensor([student_prefix + suffix_ids], dtype=torch.long, device=device)
    if not torch.equal(
        teacher_ids[0, -len(suffix_ids) :],
        student_ids[0, -len(suffix_ids) :],
    ):
        raise AssertionError("Teacher and student reference suffix tokens differ")
    return teacher_ids, student_ids, len(suffix_ids)


def capture_teacher(
    model,
    tokenizer,
    reference: PatchReference,
) -> dict[int, torch.Tensor]:
    teacher_ids, _, suffix_length = tokenize_reference_pair(
        tokenizer,
        reference.teacher_messages,
        reference.student_messages,
        reference.suffix_text,
        model.device,
    )
    captures = _capture_layers(
        model,
        teacher_ids,
        capture_all=True,
        capture_keys=False,
    )
    return {layer: capture.outputs[:, -suffix_length:, :].float().cpu() for layer, capture in captures.items()}


def capture_student_layer(
    model,
    tokenizer,
    reference: PatchReference,
    layer: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, student_ids, suffix_length = tokenize_reference_pair(
        tokenizer,
        reference.teacher_messages,
        reference.student_messages,
        reference.suffix_text,
        model.device,
    )
    captures = _capture_layers(model, student_ids, target_layer=layer)
    if layer not in captures:
        raise RuntimeError(f"Failed to capture layer {layer}")
    capture = captures[layer]
    keys = capture.keys[0, -suffix_length:, :]
    outputs = capture.outputs[0, -suffix_length:, :]
    return keys, outputs


def fit_reference_patch(
    model,
    tokenizer,
    patcher: Patcher,
    references: Sequence[PatchReference],
    *,
    method: str = "patchkv",
    lambda0: float = PATCHKV_LAMBDA0,
    memory: EstimatorMemory | None = None,
    row_scales: Sequence[float] | None = None,
) -> PatchResult:
    """Fit one patch per layer from the references.

    ``row_scales`` (optional, one value per reference) multiplies that reference's rows of H and E, which is a
    weighted least squares with weight scale**2. ``None`` keeps the original, unscaled behaviour exactly.
    """
    if not references:
        raise ValueError("At least one patch reference is required")
    if row_scales is not None and len(row_scales) != len(references):
        raise ValueError("row_scales needs one value per reference")
    _synchronize_cuda()
    start = time.monotonic()
    layers = transformer_layers(model)
    _synchronize_cuda()
    teacher_start = time.monotonic()
    teacher_outputs = [capture_teacher(model, tokenizer, ref) for ref in references]
    _synchronize_cuda()
    teacher_seconds = time.monotonic() - teacher_start
    student_seconds = 0.0
    solve_seconds = 0.0
    student_forward_count = 0
    stats: list[PatchStats] = []
    solver_device = ""
    for layer_index, layer in enumerate(layers):
        width = layer.mlp.down_proj.weight.shape[0]
        hidden_width = layer.mlp.down_proj.weight.shape[1]
        if memory is not None:
            previous = memory.get(layer_index, model.device)
        else:
            previous = torch.zeros(
                hidden_width,
                hidden_width,
                dtype=torch.float32,
                device=model.device,
            )
        key_parts: list[torch.Tensor] = []
        target_parts: list[torch.Tensor] = []
        student_start = time.monotonic()
        for ref_index, reference in enumerate(references):
            keys, student_outputs = capture_student_layer(
                model,
                tokenizer,
                reference,
                layer_index,
            )
            student_forward_count += 1
            teacher_layer = teacher_outputs[ref_index][layer_index].to(
                device=model.device,
                dtype=torch.float32,
            )
            key_rows = keys.reshape(-1, keys.shape[-1]).float()
            target_rows = (teacher_layer - student_outputs.float()).reshape(
                -1,
                student_outputs.shape[-1],
            )
            if row_scales is not None and float(row_scales[ref_index]) != 1.0:
                key_rows = key_rows * float(row_scales[ref_index])
                target_rows = target_rows * float(row_scales[ref_index])
            key_parts.append(key_rows)
            target_parts.append(target_rows)
        _synchronize_cuda()
        student_seconds += time.monotonic() - student_start
        keys_all = torch.cat(key_parts, dim=0).to(device=model.device)
        targets_all = torch.cat(target_parts, dim=0).to(device=model.device)
        if keys_all.shape[0] == 0:
            raise ValueError(f"No aligned rows for layer {layer_index}")
        solver_device = str(keys_all.device)
        _synchronize_cuda()
        solve_start = time.monotonic()
        prior = memory_tilde(previous, keys_all, method)
        result = solve_layer(keys_all, targets_all, prior, lambda0=lambda0)
        _synchronize_cuda()
        solve_seconds += time.monotonic() - solve_start
        if result.delta.shape != (width, hidden_width):
            raise RuntimeError(
                f"Patch shape mismatch at layer {layer_index}: {tuple(result.delta.shape)} != {(width, hidden_width)}"
            )
        patcher.add_patch(layer_index, result.delta)
        stats.append(
            PatchStats(
                layer=layer_index,
                rows=int(keys_all.shape[0]),
                lambda_value=result.lambda_value,
                fallback=result.fallback,
            )
        )
        if memory is not None and method not in {"no_prior", "independent_add"}:
            memory.update(layer_index, keys_all)
        del key_parts, target_parts, keys_all, targets_all, previous, prior, result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return PatchResult(
        patches=dict(patcher.patches),
        stats=stats,
        elapsed_seconds=time.monotonic() - start,
        method=method,
        teacher_seconds=teacher_seconds,
        student_seconds=student_seconds,
        solve_seconds=solve_seconds,
        student_forward_count=student_forward_count,
        solver_device=solver_device,
    )
