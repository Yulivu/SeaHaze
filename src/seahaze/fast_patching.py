from __future__ import annotations

import os
import time
from collections.abc import Sequence

import torch
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import create_sliding_window_causal_mask

from seahaze.constants import PATCHKV_LAMBDA0
from seahaze.estimator import ridge_scale
from seahaze.patching import (
    Patcher,
    _hidden_state,
    capture_teacher,
    tokenize_reference_pair,
    transformer_layers,
)
from seahaze.schema import PatchReference, PatchResult, PatchStats


def solve_layer_gpu(
    keys: torch.Tensor,
    targets: torch.Tensor,
    memory: torch.Tensor | None,
    *,
    lambda0: float,
    chunk_rows: int = 4_096,
) -> tuple[torch.Tensor, float, str | None]:
    h = keys.float()
    e = targets.float()
    if h.ndim != 2 or e.ndim != 2 or h.shape[0] != e.shape[0]:
        raise ValueError("keys and targets must be row-aligned")
    if h.device.type != "cuda":
        raise ValueError("fast solver expects CUDA keys")
    n, m = h.shape
    gram = torch.zeros(m, m, device=h.device, dtype=torch.float32)
    rhs = torch.zeros(m, e.shape[1], device=h.device, dtype=torch.float32)
    previous_mode = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for start in range(0, n, chunk_rows):
            hs = h[start : start + chunk_rows]
            es = e[start : start + chunk_rows]
            gram.addmm_(hs.T, hs)
            rhs.addmm_(hs.T, es)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_mode
    alpha = ridge_scale(gram, lambda0)
    matrix = gram
    if memory is not None:
        matrix = matrix + memory.float()
    matrix = (matrix + matrix.T) / 2
    matrix.diagonal().add_(alpha)
    fallback: str | None = None
    try:
        factor = torch.linalg.cholesky(matrix)
        solved = torch.cholesky_solve(rhs, factor)
    except torch.linalg.LinAlgError:
        fallback = "float64_solve"
        matrix64 = matrix.double()
        rhs64 = rhs.double()
        try:
            factor = torch.linalg.cholesky(matrix64)
            solved = torch.cholesky_solve(rhs64, factor).float()
        except torch.linalg.LinAlgError:
            fallback = "float64_lstsq"
            solved = torch.linalg.lstsq(matrix64, rhs64).solution.float()
    if not torch.isfinite(solved).all():
        raise FloatingPointError("Nonfinite fast patch solution")
    return solved.T.contiguous(), alpha, fallback


def _student_state(model, input_ids: torch.Tensor):
    base = model.model
    if not hasattr(base, "embed_tokens"):
        base = base.model
    inputs_embeds = base.embed_tokens(input_ids)
    cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
    position_ids = cache_position.unsqueeze(0)
    mask_kwargs = {
        "config": base.config,
        "input_embeds": inputs_embeds,
        "attention_mask": None,
        "cache_position": cache_position,
        "past_key_values": None,
        "position_ids": position_ids,
    }
    masks = {"full_attention": create_causal_mask(**mask_kwargs)}
    if getattr(base, "has_sliding_layers", False):
        masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    position_embeddings = base.rotary_emb(inputs_embeds, position_ids)
    return base, inputs_embeds, position_ids, cache_position, masks, position_embeddings


def _run_one_layer(
    layer,
    hidden: torch.Tensor,
    *,
    mask,
    position_ids: torch.Tensor,
    cache_position: torch.Tensor,
    position_embeddings,
) -> tuple[torch.Tensor, torch.Tensor]:
    captured: dict[str, torch.Tensor] = {}

    def pre_hook(module, inputs):
        del module
        captured["keys"] = inputs[0]

    handle = layer.mlp.down_proj.register_forward_pre_hook(pre_hook)
    try:
        with torch.inference_mode():
            output = layer(
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
    finally:
        handle.remove()
    return captured["keys"], _hidden_state(output)


def fit_references_fast(
    model,
    tokenizer,
    patcher: Patcher,
    references: Sequence[PatchReference],
    *,
    method: str = "patchkv",
    lambda0: float = PATCHKV_LAMBDA0,
    memory=None,
) -> PatchResult:
    if not references:
        raise ValueError("At least one reference is required")
    start = time.monotonic()
    layers = transformer_layers(model)
    teacher_outputs = [capture_teacher(model, tokenizer, reference) for reference in references]
    if os.environ.get("SEAHAZE_DEBUG_MEMORY") == "1" and torch.cuda.is_available():
        print(
            f"[fast-patch] after teacher capture bytes={torch.cuda.memory_allocated()}",
            flush=True,
        )
    student_states = []
    for reference in references:
        _, student_ids, suffix_length = tokenize_reference_pair(
            tokenizer,
            reference.teacher_messages,
            reference.student_messages,
            reference.suffix_text,
            model.device,
        )
        base, hidden, position_ids, cache_position, masks, position_embeddings = _student_state(model, student_ids)
        student_states.append(
            {
                "hidden": hidden,
                "suffix_length": suffix_length,
                "position_ids": position_ids,
                "cache_position": cache_position,
                "masks": masks,
                "position_embeddings": position_embeddings,
                "base": base,
            }
        )
    stats = []
    if os.environ.get("SEAHAZE_DEBUG_MEMORY") == "1" and torch.cuda.is_available():
        print(
            f"[fast-patch] after student state bytes={torch.cuda.memory_allocated()}",
            flush=True,
        )
    for layer_index, layer in enumerate(layers):
        key_parts = []
        target_parts = []
        old_outputs = []
        layer_keys = []
        for ref_index, state in enumerate(student_states):
            keys, output = _run_one_layer(
                layer,
                state["hidden"],
                mask=state["masks"][getattr(layer, "attention_type", "full_attention")],
                position_ids=state["position_ids"],
                cache_position=state["cache_position"],
                position_embeddings=state["position_embeddings"],
            )
            suffix = state["suffix_length"]
            layer_keys.append(keys)
            key_parts.append(keys[:, -suffix:, :].reshape(-1, keys.shape[-1]).float())
            old_outputs.append(output)
            teacher = teacher_outputs[ref_index][layer_index].to(model.device)
            target_parts.append((teacher - output[:, -suffix:, :].float()).reshape(-1, teacher.shape[-1]))
        keys_all = torch.cat(key_parts, dim=0)
        targets_all = torch.cat(target_parts, dim=0)
        prior = None
        if memory is not None:
            prior = (
                memory.get(layer_index, model.device)
                if method not in {"no_prior", "patchkv", "independent_add"}
                else None
            )
        delta, alpha, fallback = solve_layer_gpu(
            keys_all,
            targets_all,
            prior,
            lambda0=lambda0,
        )
        patcher.add_patch(layer_index, delta)
        if memory is not None and method not in {"no_prior", "patchkv", "independent_add"}:
            memory.update(layer_index, keys_all)
        for state, output, keys in zip(
            student_states,
            old_outputs,
            layer_keys,
            strict=True,
        ):
            state["hidden"] = output + (keys.float() @ delta.T).to(output.dtype)
        stats.append(
            PatchStats(
                layer=layer_index,
                rows=int(keys_all.shape[0]),
                lambda_value=alpha,
                fallback=fallback,
            )
        )
        del layer_keys, old_outputs, key_parts, target_parts, keys_all, targets_all, delta
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return PatchResult(
        patches=dict(patcher.patches),
        stats=stats,
        elapsed_seconds=time.monotonic() - start,
        method=method,
    )
