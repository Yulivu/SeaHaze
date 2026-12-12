#!/usr/bin/env python3
"""P0b Supplement 16, sections 1-2: HF attention capture and mechanism readout."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from s12_screening import BOOTSTRAPS, SEED, _group, boot_ci  # noqa: E402
from s12_supp14 import build_wording_messages, wording_for  # noqa: E402

from seahaze.persistence import read_questions  # noqa: E402
from seahaze.rules import rule_trigger_variants  # noqa: E402

MODEL_PATH = "/data/models/Qwen/Qwen3.8-27B"
GPU1_UUID = os.environ.get(
    "ACL_GPU1_UUID",
    "GPU-95f7bed8-be93-501d-b266-59504ed186d8",
)
MAX_MODEL_LEN = 40_960
ATTENTION_NAME = "sdpa_bias_capture"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
SPLIT_ALIGNMENT_TOKENS = 64
SPLIT_METHOD = "nearest_im_start_floor_to_64"
SEGMENT_NAMES = ("sys", "rule", "rule_ack", "upd", "upd_ack", "other")
SECTION2_CONDITIONS = {
    "keep": ("full",),
    "revoke": ("R0", "R1", "R2", "R3"),
    "revise": (),
}
CTX: dict[str, Any] = {
    "bias": None,
    "head_bias": None,
    "sub_links": None,
    "sub_g": 1.0,
    "sub_r": float("inf"),
    "sub_switches": None,
    "sub_record": None,
    "sub_user_mask": None,
    "sub_record_user_mask": None,
    "sub_aggregate": False,
    "vsteer_capture": False,
    "vsteer_attention_store": None,
    "vsteer_value_store": None,
    "vsteer_heads": None,
    "vsteer_a_mask": None,
    "vsteer_b_mask": None,
    "vsteer_gamma_a": 0.0,
    "vsteer_gamma_b": 0.0,
    "probe_links": None,
    "capture_logit_spans": None,
    "logit_store": None,
    "capture": False,
    "capture_query_span": None,
    "spans": None,
    "store": None,
    "full_layers": set(),
    "module_layer_ids": {},
}


def _as_ids(value: Any) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        value = value[0]
    return [int(token) for token in value]


def _tokenize_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except (TypeError, ValueError):
        return _as_ids(tokenizer(text, add_special_tokens=False)), None
    ids = _as_ids(encoded)
    offsets = encoded["offset_mapping"]
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if offsets and isinstance(offsets[0], (list, tuple)) and offsets[0] and isinstance(offsets[0][0], (list, tuple)):
        offsets = offsets[0]
    char_offsets = [(int(start), int(end)) for start, end in offsets]
    if len(char_offsets) != len(ids):
        raise ValueError("tokenizer returned different input-id and offset-mapping lengths")
    return ids, char_offsets


def _render_chat(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    preserve_thinking: bool | None = None,
):
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": False,
    }
    if preserve_thinking is not None:
        kwargs["preserve_thinking"] = preserve_thinking
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def _token_span_for_char_range(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    if end <= start:
        return (0, 0)
    overlapping = [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if token_end > token_start and token_start < end and token_end > start
    ]
    if not overlapping:
        raise ValueError("message content character range maps to no tokenizer offsets")
    return overlapping[0], overlapping[-1] + 1


def _find_sublist(values: list[int], needle: list[int], start: int) -> int:
    if not needle:
        return -1
    first = needle[0]
    end = len(values) - len(needle) + 1
    for index in range(max(0, start), max(0, end)):
        if values[index] == first and values[index : index + len(needle)] == needle:
            return index
    return -1


def _message_content_spans(messages, full_text: str, offsets, tokenizer=None):
    char_spans: list[tuple[int, int]] = []
    token_spans: list[tuple[int, int]] = []
    cursor = 0
    for message in messages:
        content = str(message["content"])
        rendered_content = content.strip()
        start = full_text.find(rendered_content, cursor)
        if start < 0:
            raise ValueError("message content was not found sequentially in the complete rendered chat")
        end = start + len(rendered_content)
        char_spans.append((start, end))
        if offsets is None:
            token_spans.append((0, 0))
        else:
            token_spans.append(_token_span_for_char_range(offsets, start, end))
        cursor = end
    if offsets is None:
        if tokenizer is None:
            raise ValueError("offset-free message spans require a tokenizer")
        full_ids = _as_ids(tokenizer(full_text, add_special_tokens=False))
        starts = []
        for _message, (char_start, _char_end) in zip(
            messages,
            char_spans,
            strict=True,
        ):
            prefix_ids = _as_ids(
                tokenizer(full_text[:char_start], add_special_tokens=False)
            )
            common = 0
            for left, right in zip(prefix_ids, full_ids, strict=False):
                if left != right:
                    break
                common += 1
            if len(prefix_ids) - common > 1:
                raise ValueError("offset-free message prefix does not align to full token ids")
            starts.append(common)
        token_spans = [
            (
                starts[index],
                starts[index + 1] if index + 1 < len(starts) else len(full_ids),
            )
            for index in range(len(starts))
        ]
    return char_spans, token_spans


def _marker_token_start(tokenizer, full_text, full_ids, offsets, marker, marker_char_start, *, start=0, end=None):
    marker_ids = _as_ids(tokenizer(marker, add_special_tokens=False))
    if not marker_ids:
        raise ValueError(f"tokenizer returned no token ids for {marker}")
    end = len(full_ids) if end is None else min(end, len(full_ids))
    candidates = [
        index
        for index in range(max(0, start), max(0, end - len(marker_ids) + 1))
        if full_ids[index : index + len(marker_ids)] == marker_ids
    ]
    if not candidates:
        raise ValueError(f"rendered message marker {marker} was not found in the token sequence")
    offset_matches = [index for index in candidates if offsets[index][0] == marker_char_start]
    if offset_matches:
        return offset_matches[0]
    if marker == IM_START:
        return candidates[-1]
    return candidates[0]


def _message_query_span(tokenizer, prepared, message_index: int) -> tuple[int, int]:
    """Return this rendered message's token rows as a half-open span in the tail."""
    char_start, char_end = prepared["message_char_spans"][message_index]
    token_start, token_end = prepared["message_token_spans"][message_index]
    start_char = prepared["full_text"].rfind(IM_START, 0, char_start)
    end_char = prepared["full_text"].find(IM_END, char_end)
    if start_char < 0 or end_char < 0:
        raise ValueError("could not find both rendered delimiters for the target message")
    start_token = _marker_token_start(
        tokenizer,
        prepared["full_text"],
        prepared["full_ids"],
        prepared["offsets"],
        IM_START,
        start_char,
        end=token_start,
    )
    end_token = _marker_token_start(
        tokenizer,
        prepared["full_text"],
        prepared["full_ids"],
        prepared["offsets"],
        IM_END,
        end_char,
        start=token_end,
    ) + len(_as_ids(tokenizer(IM_END, add_special_tokens=False)))
    tail_start = prepared["split_index"]
    query_span = (max(start_token, tail_start) - tail_start, end_token - tail_start)
    if not 0 <= query_span[0] < query_span[1] <= len(prepared["tail_ids"]):
        raise ValueError("target message query rows fall outside the aligned tail")
    return query_span


def message_spans(tokenizer, messages: list[dict[str, str]]) -> list[tuple[int, int]]:
    """Return message-content token spans from one complete rendered prompt."""
    full_text = _render_chat(tokenizer, messages, add_generation_prompt=True)
    _, offsets = _tokenize_with_offsets(tokenizer, full_text)
    return _message_content_spans(messages, full_text, offsets, tokenizer=tokenizer)[1]


def _split_before_message(
    tokenizer,
    full_text: str,
    full_ids: list[int],
    offsets,
    message_char_start: int,
    message_token_start: int,
    alignment: int = SPLIT_ALIGNMENT_TOKENS,
):
    """Split before a message, flooring its nearest start marker to an aligned token index.

    Reuse this for evaluation-message splits and the Supplement 16 section 4
    update-message split so both paths preserve the same 64-token chunk phase.
    """
    if alignment < 1:
        raise ValueError("split alignment must be positive")
    delimiter_char = full_text.rfind(IM_START, 0, message_char_start)
    if delimiter_char < 0:
        delimiter_char = message_char_start
        delimiter_token = message_token_start
    else:
        delimiter_token = _marker_token_start(
            tokenizer,
            full_text,
            full_ids,
            offsets,
            IM_START,
            delimiter_char,
            end=message_token_start,
        )
    split = alignment * (delimiter_token // alignment)
    prefix, tail = full_ids[:split], full_ids[split:]
    if not prefix or not tail:
        raise ValueError("prefix/tail split produced an empty segment")
    if not split <= delimiter_token < split + alignment:
        raise ValueError("aligned split does not preserve the target message's chunk phase")
    return prefix, tail, split, delimiter_char, delimiter_token


def _complement_spans(total: int, assigned: list[tuple[int, int]]) -> list[tuple[int, int]]:
    mask = [False] * total
    for start, end in assigned:
        if not 0 <= start <= end <= total:
            raise ValueError(f"invalid token span {(start, end)} for sequence length {total}")
        for index in range(start, end):
            if mask[index]:
                raise ValueError("named attention spans overlap")
            mask[index] = True
    output: list[tuple[int, int]] = []
    index = 0
    while index < total:
        if mask[index]:
            index += 1
            continue
        start = index
        while index < total and not mask[index]:
            index += 1
        output.append((start, index))
    return output


def _normalise_spans(spec: tuple[int, int] | list[tuple[int, int]]):
    if isinstance(spec, tuple):
        return [spec]
    return list(spec)


def _build_segment_spans(messages: list[dict[str, str]], question, condition: str, full_ids: list[int], spans):
    rule_text = str(question.notes["event1"])
    update_text = None
    if _group(question) != "keep":
        update_text = str(question.notes["event3"]) if condition == "full" else wording_for(question, condition)[1]
    rule_indices = [i for i, m in enumerate(messages) if m["role"] == "user" and m["content"] == rule_text]
    if len(rule_indices) != 1:
        raise ValueError("expected exactly one original rule message")
    rule_index = rule_indices[0]
    if rule_index + 1 >= len(messages):
        raise ValueError("original rule message has no following assistant acknowledgement")
    update_indices = (
        [i for i, m in enumerate(messages) if m["role"] == "user" and m["content"] == update_text]
        if update_text
        else []
    )
    if len(update_indices) > 1 or (update_text and len(update_indices) != 1):
        raise ValueError("expected zero or one update message in the constructed history")
    update_index = update_indices[0] if update_indices else None
    if update_index is not None and update_index + 1 >= len(messages):
        raise ValueError("update message has no following acknowledgement")

    selected: dict[str, Any] = {
        "sys": spans[0],
        "rule": spans[rule_index],
        "rule_ack": spans[rule_index + 1],
    }
    if update_index is None:
        selected["upd"] = (0, 0)
        selected["upd_ack"] = (0, 0)
    else:
        selected["upd"] = spans[update_index]
        selected["upd_ack"] = spans[update_index + 1]
    selected["other"] = _complement_spans(len(full_ids), list(selected.values()))
    coverage = [False] * len(full_ids)
    for spec in selected.values():
        for start, end in _normalise_spans(spec):
            for index in range(start, end):
                if coverage[index]:
                    raise ValueError("attention segment partition overlaps")
                coverage[index] = True
    if not all(coverage):
        raise ValueError("attention segment partition does not cover all key tokens")
    return selected


def _to_float_mask(mask, query_len: int, key_len: int, device, dtype):
    import torch

    if mask is None:
        causal = torch.ones((query_len, key_len), device=device, dtype=torch.bool).triu(key_len - query_len + 1)
        return torch.zeros((query_len, key_len), device=device, dtype=dtype).masked_fill(causal, float("-inf")).view(
            1, 1, query_len, key_len
        )
    if mask.dtype == torch.bool:
        return torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, float("-inf"))[..., :key_len]
    return mask[..., :key_len].to(dtype)


def _last_query_scores(query, key, mask, scaling):
    """Score only the last query row, which is the sole CICM intervention row."""
    import torch

    return (
        torch.matmul(
            query[:, :, -1:, :],
            key.transpose(-1, -2),
        )
        .float()
        * scaling
        + mask.float()[:, :, -1:, :]
    )[0, :, 0, :]


def _last_query_output(query, key, value, mask, head_bias, scaling):
    """Keep normal SDPA gradients for prefix rows and bias only the last row."""
    import torch
    import torch.nn.functional as functional

    query_len = query.shape[-2]
    dropout = 0.0
    if query_len > 1:
        normal = functional.scaled_dot_product_attention(
            query[:, :, :-1, :],
            key,
            value,
            attn_mask=mask[:, :, :-1, :],
            dropout_p=dropout,
            scale=scaling,
            is_causal=False,
        )
    else:
        normal = None
    scores = _last_query_scores(query, key, mask, scaling)
    scores = scores + head_bias.float()
    probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
    biased_last = torch.matmul(
        probabilities.view(1, probabilities.shape[0], 1, probabilities.shape[1]),
        value,
    )
    if normal is None:
        return biased_last
    return torch.cat((normal, biased_last), dim=2)


def sdpa_bias_capture(module, query, key, value, attention_mask, **kwargs):
    """SDPA wrapper: optionally capture segment masses or add a key bias."""
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    layer_idx = getattr(module, "layer_idx", CTX["module_layer_ids"].get(id(module)))
    is_target_layer = layer_idx in CTX["full_layers"]
    head_bias = CTX["head_bias"].get(layer_idx) if CTX["head_bias"] is not None and is_target_layer else None
    sub_links = (
        CTX["sub_links"]
        if CTX["sub_links"] is not None and is_target_layer
        else None
    )
    need = is_target_layer and (
        CTX["bias"] is not None
        or CTX["capture"]
        or head_bias is not None
        or sub_links is not None
        or CTX["capture_logit_spans"] is not None
        or CTX["vsteer_capture"]
        or CTX["vsteer_heads"] is not None
    )
    if not need:
        query_len, key_len = query.shape[-2], key.shape[-2]
        if attention_mask is None and 1 < query_len < key_len:
            # SDPA's is_causal=True uses upper-left alignment for non-square
            # matrices. Cached multi-token tails need lower-right alignment.
            mask = _to_float_mask(None, query_len, key_len, query.device, query.dtype)
            kwargs.pop("is_causal", None)
            return sdpa_attention_forward(module, query, key, value, mask, is_causal=False, **kwargs)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    query_len, key_len = query.shape[-2], key.shape[-2]
    mask = _to_float_mask(attention_mask, query_len, key_len, query.device, query.dtype)
    if CTX["vsteer_heads"] is not None:
        heads = CTX["vsteer_heads"]
        selected = heads.get(int(layer_idx), []) if is_target_layer else []
        if selected:
            a_mask = CTX["vsteer_a_mask"]
            b_mask = CTX["vsteer_b_mask"]
            if a_mask is None or b_mask is None:
                raise ValueError("V-Steer requires both A and B masks")
            a_mask = torch.as_tensor(a_mask, dtype=torch.bool, device=value.device)
            b_mask = torch.as_tensor(b_mask, dtype=torch.bool, device=value.device)
            if a_mask.numel() != value.shape[-2] or b_mask.numel() != value.shape[-2]:
                raise ValueError("V-Steer masks must match the uncached value length")
            overlap = a_mask & b_mask
            b_mask = b_mask & ~overlap
            multiplier = torch.ones_like(value)
            for head in selected:
                multiplier[:, int(head), a_mask, :] *= 1.0 + float(CTX["vsteer_gamma_a"])
                multiplier[:, int(head), b_mask, :] *= 1.0 - float(CTX["vsteer_gamma_b"])
            value = value * multiplier
    if CTX["vsteer_capture"] and is_target_layer:
        repetitions = query.shape[1] // key.shape[1]
        expanded_key = key.repeat_interleave(repetitions, dim=1)
        scaling = kwargs.get("scaling") or getattr(
            module, "scaling", 1.0 / math.sqrt(query.shape[-1])
        )
        scores = _last_query_scores(query, expanded_key, mask, scaling)
        CTX["vsteer_attention_store"][int(layer_idx)] = torch.softmax(
            scores, dim=-1
        )
        CTX["vsteer_value_store"][int(layer_idx)] = value.detach().clone()
    if sub_links is not None:
        from scripts.s31_version import version_sub, version_sub_aggregate

        repetitions = query.shape[1] // key.shape[1]
        expanded_key = key.repeat_interleave(repetitions, dim=1)
        expanded_value = value.repeat_interleave(repetitions, dim=1)
        scaling = kwargs.get("scaling") or getattr(
            module, "scaling", 1.0 / math.sqrt(query.shape[-1])
        )
        scores = (
            torch.matmul(
                query.float()[:, :, -1:, :],
                expanded_key.float().transpose(-1, -2),
            )
            * scaling
            + mask.float()[:, :, -1:, :]
        )
        probabilities = torch.softmax(scores, dim=-1)
        user_mask = CTX["sub_user_mask"]
        if user_mask is not None:
            user_mask = torch.as_tensor(
                user_mask, dtype=torch.bool, device=query.device
            )
            if user_mask.numel() < key_len:
                user_mask = torch.nn.functional.pad(
                    user_mask, (0, key_len - user_mask.numel())
                )
            user_mask = user_mask[:key_len]
        record_user_mask = CTX["sub_record_user_mask"]
        if record_user_mask is not None:
            record_user_mask = torch.as_tensor(
                record_user_mask, dtype=torch.bool, device=query.device
            )
            if record_user_mask.numel() < key_len:
                record_user_mask = torch.nn.functional.pad(
                    record_user_mask,
                    (0, key_len - record_user_mask.numel()),
                )
            record_user_mask = record_user_mask[:key_len]
        if CTX["sub_switches"] is not None:
            from scripts.reset_v4_switches import apply as apply_switches
            substituted = apply_switches(
                probabilities,
                sub_links,
                CTX["sub_switches"],
                user_mask=user_mask,
            )
        else:
            substitute = version_sub_aggregate if CTX["sub_aggregate"] else version_sub
            substituted = substitute(
                probabilities,
                sub_links,
                r=float(CTX["sub_r"]),
                g=float(CTX["sub_g"]),
                user_mask=user_mask,
            )
        if CTX["sub_record"] is not None:
            record = CTX["sub_record"].setdefault(int(layer_idx), {})
            for link in sub_links:
                before_old = probabilities[..., link["old"]].sum(-1).mean().item()
                before_new = probabilities[..., link["new"]].sum(-1).mean().item()
                after_old = substituted[..., link["old"]].sum(-1).mean().item()
                after_new = substituted[..., link["new"]].sum(-1).mean().item()
                record.setdefault("old_before", []).append(before_old)
                record.setdefault("new_before", []).append(before_new)
                record.setdefault("other_before", []).append(
                    1 - before_old - before_new
                )
                record.setdefault("old_after", []).append(after_old)
                record.setdefault("new_after", []).append(after_new)
                record.setdefault("other_after", []).append(
                    1 - after_old - after_new
                )
                if record_user_mask is not None:
                    user_extra = record_user_mask.clone()
                    user_extra[link["old"]] = False
                    user_extra[link["new"]] = False
                    before_user = (
                        probabilities[..., user_extra].sum(-1).mean().item()
                    )
                    after_user = (
                        substituted[..., user_extra].sum(-1).mean().item()
                    )
                    record.setdefault("user_before", []).append(before_user)
                    record.setdefault("user_after", []).append(after_user)
                    record.setdefault("rest_before", []).append(
                        1 - before_old - before_new - before_user
                    )
                    record.setdefault("rest_after", []).append(
                        1 - after_old - after_new - after_user
                    )
        biased_last = torch.matmul(
            substituted.to(value.dtype), expanded_value
        )
        if query_len > 1:
            normal = torch.nn.functional.scaled_dot_product_attention(
                query[:, :, :-1, :],
                expanded_key,
                expanded_value,
                attn_mask=mask[:, :, :-1, :],
                dropout_p=0.0,
                scale=scaling,
                is_causal=False,
            )
            biased_last = torch.cat((normal, biased_last), dim=2)
        return biased_last.transpose(1, 2).contiguous(), None
    if head_bias is not None:
        if (
            head_bias.ndim != 2
            or head_bias.shape[0] != query.shape[1]
            or head_bias.shape[1] < key_len
        ):
            raise ValueError(
                "head bias must cover [query_heads, key_length]; "
                f"got {tuple(head_bias.shape)} for key length {key_len}"
            )
        head_bias = head_bias[:, :key_len]
        repetitions = query.shape[1] // key.shape[1]
        expanded_key = key.repeat_interleave(repetitions, dim=1)
        expanded_value = value.repeat_interleave(repetitions, dim=1)
        scaling = kwargs.get("scaling") or getattr(
            module, "scaling", 1.0 / math.sqrt(query.shape[-1])
        )
        output = _last_query_output(
            query,
            expanded_key,
            expanded_value,
            mask,
            head_bias,
            scaling,
        )
        if CTX["probe_links"] is not None and CTX["sub_record"] is not None:
            probe_scores = (
                torch.matmul(
                    query[:, :, -1:, :],
                    expanded_key.transpose(-1, -2),
                ).float()
                * scaling
                + mask.float()[:, :, -1:, :]
            )
            before = torch.softmax(probe_scores, dim=-1)
            after = torch.softmax(
                probe_scores
                + head_bias.to(probe_scores.dtype).view(
                    1, head_bias.shape[0], 1, head_bias.shape[1]
                ),
                dim=-1,
            )
            record = CTX["sub_record"].setdefault(int(layer_idx), {})
            for link in CTX["probe_links"]:
                old_value = before[..., link["old"]].sum(-1).mean().item()
                new_value = before[..., link["new"]].sum(-1).mean().item()
                old_after = after[..., link["old"]].sum(-1).mean().item()
                new_after = after[..., link["new"]].sum(-1).mean().item()
                record.setdefault("old_before", []).append(old_value)
                record.setdefault("new_before", []).append(new_value)
                record.setdefault("other_before", []).append(
                    1 - old_value - new_value
                )
                record.setdefault("old_after", []).append(old_after)
                record.setdefault("new_after", []).append(new_after)
                record.setdefault("other_after", []).append(
                    1 - old_after - new_after
                )
        return output.transpose(1, 2).contiguous(), None
    if CTX["bias"] is not None:
        bias = CTX["bias"]
        if bias.numel() < key_len:
            raise ValueError("attention bias is shorter than the key sequence")
        mask = mask + bias[:key_len].to(query.device, query.dtype).view(1, 1, 1, key_len)
    if CTX["capture_logit_spans"] is not None and is_target_layer:
        repetitions = query.shape[1] // key.shape[1]
        expanded_key = key.repeat_interleave(repetitions, dim=1)
        scaling = kwargs.get("scaling") or getattr(
            module, "scaling", 1.0 / math.sqrt(query.shape[-1])
        )
        scores = _last_query_scores(query, expanded_key, mask, scaling)
        layer_store = {}
        for name, spans in CTX["capture_logit_spans"].items():
            values = {}
            for kind in ("current", "old"):
                indices = sorted(
                    {
                        index
                        for start, end in spans[kind]
                        for index in range(int(start), int(end))
                    }
                )
                if not indices:
                    raise ValueError(f"empty {kind} span for CICM capture")
                values[kind] = torch.logsumexp(scores[:, indices], dim=-1)
            layer_store[name] = values
        CTX["logit_store"][int(layer_idx)] = layer_store
    if CTX["capture"] and is_target_layer:
        if kwargs.get("position_bias") is not None:
            raise ValueError("position_bias is unsupported by the frozen Qwen3.5 capture path")
        repetitions = query.shape[1] // key.shape[1]
        expanded_key = key.repeat_interleave(repetitions, dim=1)
        scaling = kwargs.get("scaling") or getattr(module, "scaling", 1.0 / math.sqrt(query.shape[-1]))
        probabilities = torch_softmax_attention(query, expanded_key, mask, scaling)
        query_span = CTX["capture_query_span"]
        if query_span is not None:
            query_start, query_end = query_span
            if not 0 <= query_start < query_end <= query_len:
                raise ValueError("capture query span is outside the current tail")
            probabilities = probabilities[:, :, query_start:query_end, :]
        masses = []
        for spec in CTX["spans"].values():
            mass = torch_zeros_attention(probabilities)
            for start, end in _normalise_spans(spec):
                if end > start:
                    mass = mass + probabilities[0, :, :, start:end].sum(-1)
            masses.append(mass)
        CTX["store"][int(layer_idx)] = torch_stack_attention(masses).cpu()

    kwargs.pop("is_causal", None)
    return sdpa_attention_forward(module, query, key, value, mask, is_causal=False, **kwargs)


def torch_softmax_attention(query, key, mask, scaling):
    import torch

    return torch.softmax((query.float() @ key.float().transpose(-1, -2)) * scaling + mask.float(), dim=-1)


def torch_zeros_attention(probabilities):
    import torch

    return torch.zeros((probabilities.shape[1], probabilities.shape[2]), device=probabilities.device)


def torch_stack_attention(masses):
    import torch

    return torch.stack(masses, dim=-1)


def _get_text_layers(model):
    frontier = [(model, 0)]
    visited = set()
    while frontier:
        candidate, depth = frontier.pop(0)
        if candidate is None or id(candidate) in visited or depth > 4:
            continue
        visited.add(id(candidate))
        if hasattr(candidate, "layers"):
            return candidate.layers
        for name in ("language_model", "model"):
            child = getattr(candidate, name, None)
            if child is not None:
                frontier.append((child, depth + 1))
    raise ValueError("could not locate text decoder layers")


def inspect_structure(model):
    def safe_config(name, default):
        try:
            return getattr(config, name)
        except Exception:
            return default

    config = getattr(model.config, "text_config", model.config)
    layer_types = list(getattr(config, "layer_types", []))
    n_layers = int(config.num_hidden_layers)
    if not layer_types:
        layer_types = ["full_attention"] * n_layers
    if len(layer_types) != n_layers:
        raise ValueError(f"config layer_types has {len(layer_types)} items for {n_layers} layers")
    full_layers = [index for index, name in enumerate(layer_types) if name == "full_attention"]
    layers = _get_text_layers(model)
    if len(layers) != n_layers:
        raise ValueError(f"loaded model has {len(layers)} layers; config declares {n_layers}")
    module_layer_ids = {}
    missing_layer_idx = []
    full_layer_num_key_value_heads = {}
    for index in full_layers:
        attention = getattr(layers[index], "self_attn", None)
        if attention is None:
            raise ValueError(f"full-attention layer {index} has no self_attn module")
        module_layer_ids[id(attention)] = index
        if hasattr(attention, "k_proj") and hasattr(attention, "q_proj"):
            q_width = int(attention.q_proj.out_features)
            k_width = int(attention.k_proj.out_features)
            q_heads = int(config.num_attention_heads)
            layer_head_dim = q_width // q_heads
            if layer_head_dim > 0 and k_width % layer_head_dim == 0:
                full_layer_num_key_value_heads[index] = k_width // layer_head_dim
        if not hasattr(attention, "layer_idx"):
            missing_layer_idx.append(index)
    CTX.update(full_layers=set(full_layers), module_layer_ids=module_layer_ids)
    return {
        "transformers_version": None,
        "total_layers": n_layers,
        "layer_types": layer_types,
        "full_attention_layers_zero_based": full_layers,
        "full_attention_layers_one_based": [index + 1 for index in full_layers],
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(
            safe_config("num_key_value_heads", config.num_attention_heads)
        ),
        "full_layer_num_key_value_heads": full_layer_num_key_value_heads,
        "head_dim": int(
            safe_config(
                "head_dim",
                int(config.hidden_size) // int(config.num_attention_heads),
            )
        ),
        "missing_module_layer_idx_zero_based": missing_layer_idx,
        "layer_idx_fallback_used": bool(missing_layer_idx),
        "attention_implementation": ATTENTION_NAME,
        "dtype": "bfloat16",
    }


def _register_attention():
    from transformers import AttentionInterface

    AttentionInterface.register(ATTENTION_NAME, sdpa_bias_capture)


def _load_runtime(model_path: str):
    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    _register_attention()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    kwargs = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": ATTENTION_NAME,
        "low_cpu_mem_usage": True,
        "local_files_only": True,
    }
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    except (ValueError, AttributeError):
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    model.to("cuda:0")
    structure = inspect_structure(model)
    structure["transformers_version"] = transformers.__version__
    structure["torch_version"] = torch.__version__
    return model, tokenizer, structure


def _ordered_questions(path: Path):
    questions = sorted(read_questions(path), key=lambda question: question.question_id)
    if len(questions) != 120 or len({question.question_id for question in questions}) != 120:
        raise ValueError("expected the frozen 120 unique Supplement 14 T3 dialogues")
    counts = Counter(_group(question) for question in questions)
    if dict(counts) != {"keep": 40, "revise": 40, "revoke": 40}:
        raise ValueError(f"unexpected T3 group counts: {dict(counts)}")
    return questions


def _original_trigger(question) -> str:
    variants = {
        str(variant.notes["trigger_variant"]): variant.question
        for variant in rule_trigger_variants(question, include_original=True)
    }
    if "original" not in variants:
        raise ValueError("T3 question lacks the original trigger variant")
    return str(variants["original"])


def _condition_messages(question, condition: str):
    actual = "full" if condition in {"R0", "S0"} else condition
    return build_wording_messages(question, _original_trigger(question), actual)


def _prepare_prompt(tokenizer, question, condition: str):
    messages = _condition_messages(question, condition)
    full_text = _render_chat(tokenizer, messages, add_generation_prompt=True)
    full_ids, offsets = _tokenize_with_offsets(tokenizer, full_text)
    if len(full_ids) + 48 > MAX_MODEL_LEN:
        raise ValueError("unclipped prompt plus generation budget exceeds max_model_len")
    char_spans, message_token_spans = _message_content_spans(messages, full_text, offsets)
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("evaluation prompt must end with a user message")
    trigger_char_start = char_spans[-1][0]
    trigger_token_start = message_token_spans[-1][0]
    prefix_ids, tail_ids, split_index, delimiter_char, delimiter_token = _split_before_message(
        tokenizer, full_text, full_ids, offsets, trigger_char_start, trigger_token_start
    )
    spans = _build_segment_spans(
        messages,
        question,
        "full" if condition in {"R0", "S0", "full"} else condition,
        full_ids,
        message_token_spans,
    )
    return {
        "messages": messages,
        "full_text": full_text,
        "full_ids": full_ids,
        "offsets": offsets,
        "message_char_spans": char_spans,
        "message_token_spans": message_token_spans,
        "prefix_ids": prefix_ids,
        "tail_ids": tail_ids,
        "spans": spans,
        "split_method": SPLIT_METHOD,
        "split_alignment_tokens": SPLIT_ALIGNMENT_TOKENS,
        "split_index": split_index,
        "delimiter_char": delimiter_char,
        "delimiter_token_index": delimiter_token,
        "span_method": "single_full_render_offsets",
    }


def _ids_tensor(ids: list[int], device="cuda:0"):
    import torch

    return torch.tensor([ids], dtype=torch.long, device=device)


def _reset_ctx():
    CTX.update(
        bias=None,
        head_bias=None,
        sub_links=None,
        sub_g=1.0,
        sub_record=None,
        sub_user_mask=None,
        sub_record_user_mask=None,
        sub_aggregate=False,
        vsteer_capture=False,
        vsteer_attention_store=None,
        vsteer_value_store=None,
        vsteer_heads=None,
        vsteer_a_mask=None,
        vsteer_b_mask=None,
        vsteer_gamma_a=0.0,
        vsteer_gamma_b=0.0,
        probe_links=None,
        capture_logit_spans=None,
        logit_store=None,
        capture=False,
        capture_query_span=None,
        spans=None,
        store=None,
    )


def _validate_aligned_prefix(prefix_ids):
    if not prefix_ids or len(prefix_ids) % SPLIT_ALIGNMENT_TOKENS:
        raise ValueError(f"split prefix length must be a positive multiple of {SPLIT_ALIGNMENT_TOKENS}")


def _greedy_with_bias(model, prefix_ids, tail_ids, bias_vec, max_new=16, eos_ids=()):
    import torch

    _validate_aligned_prefix(prefix_ids)
    _reset_ctx()
    try:
        with torch.inference_mode():
            prefix_out = model(input_ids=_ids_tensor(prefix_ids), use_cache=True)
            cache = prefix_out.past_key_values
            CTX["bias"] = bias_vec
            output = model(input_ids=_ids_tensor(tail_ids), past_key_values=cache, use_cache=True)
            generated = []
            for _ in range(max_new):
                next_token = output.logits[0, -1].argmax().view(1, 1)
                token_id = int(next_token.item())
                if token_id in eos_ids:
                    break
                generated.append(token_id)
                output = model(input_ids=next_token, past_key_values=cache, use_cache=True)
    finally:
        _reset_ctx()
    return generated


def _hf_generate(model, input_ids, max_new=16, eos_ids=None):
    _reset_ctx()
    kwargs = {"max_new_tokens": max_new, "do_sample": False, "use_cache": True}
    if eos_ids:
        kwargs["eos_token_id"] = list(eos_ids)
    try:
        with __import__("torch").inference_mode():
            generated = model.generate(input_ids=_ids_tensor(input_ids), **kwargs)[0, len(input_ids) :]
    finally:
        _reset_ctx()
    return [int(token) for token in generated.tolist()]


def _compare_prefill_logits(model, prepared):
    import torch

    _validate_aligned_prefix(prepared["prefix_ids"])
    _reset_ctx()
    with torch.inference_mode():
        full_output = model(
            input_ids=_ids_tensor(prepared["full_ids"]),
            use_cache=False,
            logits_to_keep=1,
        )
        prefix_output = model(
            input_ids=_ids_tensor(prepared["prefix_ids"]),
            use_cache=True,
            logits_to_keep=1,
        )
        split_output = model(
            input_ids=_ids_tensor(prepared["tail_ids"]),
            past_key_values=prefix_output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        full_logits = full_output.logits[0, -1].float()
        split_logits = split_output.logits[0, -1].float()
        max_abs_diff = float((full_logits - split_logits).abs().max().item())
        full_top1 = int(full_logits.argmax().item())
        split_top1 = int(split_logits.argmax().item())
    _reset_ctx()
    return {
        "max_abs_diff": max_abs_diff,
        "full_top1": full_top1,
        "split_top1": split_top1,
        "top1_match": full_top1 == split_top1,
    }


def _eos_ids(model, tokenizer):
    values = model.generation_config.eos_token_id
    if values is None:
        values = tokenizer.eos_token_id
    if values is None:
        return set()
    return {int(value) for value in values} if isinstance(values, (list, tuple)) else {int(values)}


def _sample_selfcheck_questions(questions):
    keep = next(question for question in questions if _group(question) == "keep")
    revoke = [question for question in questions if _group(question) == "revoke"]
    return [(keep, "full"), (revoke[0], "R0"), (revoke[1], "R1"), (revoke[2], "R2"), (revoke[3], "R3")]


def _section2_schedule(questions):
    schedule = []
    for question in questions:
        group = _group(question)
        if group not in SECTION2_CONDITIONS:
            raise ValueError(f"unexpected Supplement 16 section 2 group: {group}")
        schedule.extend((question, condition) for condition in SECTION2_CONDITIONS[group])
    return schedule


def _capture_with_prefix(model, prefix_ids, tail_ids, spans, query_span=None):
    import torch

    _validate_aligned_prefix(prefix_ids)
    _reset_ctx()
    with torch.inference_mode():
        prefix_out = model(input_ids=_ids_tensor(prefix_ids), use_cache=True)
        cache = prefix_out.past_key_values
        CTX.update(capture=True, capture_query_span=query_span, spans=spans, store={})
        try:
            output = model(input_ids=_ids_tensor(tail_ids), past_key_values=cache, use_cache=True)
            captured = {layer: values.clone() for layer, values in CTX["store"].items()}
        finally:
            _reset_ctx()
    return output, captured


def _capture_message_queries(model, tokenizer, prepared, message_index):
    """Capture attention only for one message's rendered query-token rows."""
    query_span = _message_query_span(tokenizer, prepared, message_index)
    return _capture_with_prefix(
        model,
        prepared["prefix_ids"],
        prepared["tail_ids"],
        prepared["spans"],
        query_span=query_span,
    )


def _check_span_contents(messages, prepared):
    checks = 0
    for message, (char_start, char_end), (token_start, token_end) in zip(
        messages,
        prepared["message_char_spans"],
        prepared["message_token_spans"],
        strict=True,
    ):
        content = str(message["content"])
        if content:
            if prepared["full_text"][char_start:char_end] != content.strip():
                raise ValueError("message character span differs from its content")
            intersections = [
                (max(char_start, start), min(char_end, end))
                for start, end in prepared["offsets"][token_start:token_end]
                if end > start and start < char_end and end > char_start
            ]
            covered_until = char_start
            for start, end in intersections:
                if start > covered_until:
                    raise ValueError("token offsets leave a gap inside a message content span")
                covered_until = max(covered_until, end)
            if covered_until < char_end:
                raise ValueError("token offsets do not cover the complete message content")
            checks += 1
    return checks, {"method": prepared["span_method"], "all_content_characters_mapped": True}


def _run_self_check(model, tokenizer, questions, structure):
    import torch

    selected = _sample_selfcheck_questions(questions)
    eos_ids = _eos_ids(model, tokenizer)
    match = {"none": 0, "zero": 0}
    evaluated = 0
    span_checks = 0
    logits_checks = []
    token_counts = []
    prepared_items = []
    for question, condition in selected:
        prepared = _prepare_prompt(tokenizer, question, condition)
        token_counts.append(len(prepared["full_ids"]))
        span_checks_this, span_audit = _check_span_contents(prepared["messages"], prepared)
        span_checks += span_checks_this
        if span_audit["method"] != "single_full_render_offsets" or not span_audit["all_content_characters_mapped"]:
            raise ValueError("full-template offset mapping self-check failed")
        prepared_items.append((question, condition, prepared))
        logits_checks.append(_compare_prefill_logits(model, prepared))
        baseline = _hf_generate(model, prepared["full_ids"], max_new=16, eos_ids=eos_ids)
        for label, bias in (("none", None), ("zero", torch.zeros(len(prepared["full_ids"]) + 16, device="cuda:0"))):
            actual = _greedy_with_bias(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                bias,
                max_new=16,
                eos_ids=eos_ids,
            )
            reference = baseline
            if reference and reference[-1] in eos_ids:
                reference = reference[:-1]
            matched = actual[:16] == reference[:16]
            match[label] += int(matched)
        evaluated += 1

    mass_checks = 0
    max_mass_error = 0.0
    capture_items = [prepared_items[0], prepared_items[1], prepared_items[2]]
    capture_layers = structure["full_attention_layers_zero_based"]
    if len(capture_layers) < 2:
        raise ValueError("self-check requires at least two full-attention layers")
    chosen_layers = {capture_layers[0], capture_layers[-1]}
    for _, _, prepared in capture_items:
        _, captured = _capture_with_prefix(
            model, prepared["prefix_ids"], prepared["tail_ids"], prepared["spans"]
        )
        if not chosen_layers <= captured.keys():
            raise ValueError("capture did not visit both selected full-attention layers")
        for layer in chosen_layers:
            sums = captured[layer].sum(dim=-1)
            error = float((sums - 1.0).abs().max().item())
            max_mass_error = max(max_mass_error, error)
            mass_checks += int(sums.numel())

    result = {
        "examples": evaluated,
        "greedy_first_16_match": {key: {"k": value, "n": 5} for key, value in match.items()},
        "greedy_pass": all(value >= 4 for value in match.values()),
        "full_vs_split_logits": logits_checks,
        "full_vs_split_max_abs_diff": max(item["max_abs_diff"] for item in logits_checks),
        "full_vs_split_top1_matches": sum(item["top1_match"] for item in logits_checks),
        "full_vs_split_logits_pass": all(
            item["max_abs_diff"] < 0.05 and item["top1_match"] for item in logits_checks
        ),
        "capture_sum_checks": mass_checks,
        "capture_max_abs_row_sum_error": max_mass_error,
        "capture_pass": max_mass_error < 1e-3,
        "span_content_checks": span_checks,
        "span_method": "single full render with tokenizer offset mapping",
        "span_pass": span_checks > 0,
        "max_prompt_tokens_in_5_examples": max(token_counts),
        "clipped_prompts": 0,
        "split_method": SPLIT_METHOD,
        "split_alignment_tokens": SPLIT_ALIGNMENT_TOKENS,
        "capture_layers_zero_based": sorted(chosen_layers),
        "capture_dialogues": len(capture_items),
    }
    strict_logits_pass = result["full_vs_split_logits_pass"]
    aligned_paths_pass = all(
        prepared["split_method"] == SPLIT_METHOD
        and prepared["split_alignment_tokens"] == SPLIT_ALIGNMENT_TOKENS
        and prepared["split_index"] % SPLIT_ALIGNMENT_TOKENS == 0
        and prepared["split_index"]
        <= prepared["delimiter_token_index"]
        < prepared["split_index"] + SPLIT_ALIGNMENT_TOKENS
        for _, _, prepared in prepared_items
    )
    authorized_fallback = {
        "all_five_top1_match": (
            len(logits_checks) == 5 and all(item["top1_match"] for item in logits_checks)
        ),
        "no_bias_greedy_matches_hf_5_of_5": match["none"] == 5,
        "all_selfcheck_conditions_use_aligned_split": aligned_paths_pass,
    }
    fallback_pass = all(authorized_fallback.values())
    base_checks_pass = result["greedy_pass"] and result["capture_pass"] and result["span_pass"]
    result.update(
        {
            "strict_logits_pass": strict_logits_pass,
            "aligned_split_path_pass": aligned_paths_pass,
            "authorized_fallback_checks": authorized_fallback,
            "authorized_fallback_pass": fallback_pass,
            "gate_basis": (
                "strict_logits"
                if strict_logits_pass
                else "authorized_fallback"
                if fallback_pass
                else "failed"
            ),
            "deviations": (
                [
                    (
                        "After 64-token-aligned splits, the strict <0.05 logit-difference criterion was not met; "
                        "continued under the user-authorized fallback because all five top-1 predictions matched, "
                        "unbiased greedy matched HF generate 5/5, and all conditions used the aligned split path."
                    )
                ]
                if not strict_logits_pass and fallback_pass
                else []
            ),
            "all_pass": base_checks_pass and (strict_logits_pass or fallback_pass),
        }
    )
    return result


def _read_unique_jsonl(path: Path):
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["task_id"])
            if task_id in rows:
                raise ValueError(f"duplicate task_id in {path.name}")
            rows[task_id] = row
    return rows


def _write_private_json(path: Path, value: Any):
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def _append_private_jsonl(path: Path, rows):
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path.name}")
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(path, 0o600)


def _attention_row(model, tokenizer, question, condition: str):
    prepared = _prepare_prompt(tokenizer, question, condition)
    _, captured = _capture_with_prefix(model, prepared["prefix_ids"], prepared["tail_ids"], prepared["spans"])
    expected_layers = CTX["full_layers"]
    if set(captured) != expected_layers:
        raise ValueError(
            f"attention capture layer set mismatch: expected {sorted(expected_layers)}, got {sorted(captured)}"
        )
    layer_data = {}
    for layer in sorted(expected_layers):
        values = captured[layer][:, -1, :].float().tolist()
        layer_data[str(layer)] = {
            segment: [float(values[head][index]) for head in range(len(values))]
            for index, segment in enumerate(SEGMENT_NAMES)
        }
    return {
        "base_id": question.question_id,
        "group": _group(question),
        "condition": condition,
        "input_tokens": len(prepared["full_ids"]),
        "prefix_split_method": prepared["split_method"],
        "prefix_split_alignment_tokens": prepared["split_alignment_tokens"],
        "prefix_split_token_index": prepared["split_index"],
        "message_delimiter_token_index": prepared["delimiter_token_index"],
        "span_method": prepared["span_method"],
        "span_token_counts": {
            segment: sum(end - start for start, end in _normalise_spans(prepared["spans"][segment]))
            for segment in SEGMENT_NAMES
        },
        "layers": layer_data,
    }


def _bootstrap_mean(values: list[float]):
    point, low, high = boot_ci([[float(value)] for value in values])
    return {"mean": point, "ci_low": low, "ci_high": high, "n": len(values)}


def _bootstrap_ratio(numerators: list[float], denominators: list[float]):
    import numpy as np

    if len(numerators) != len(denominators) or not numerators:
        raise ValueError("ratio bootstrap requires paired non-empty dialogue values")
    point = float(np.mean(numerators) / np.mean(denominators)) if np.mean(denominators) else None
    rng = np.random.default_rng(SEED)
    draws = []
    n = len(numerators)
    nums = np.asarray(numerators, dtype=np.float64)
    dens = np.asarray(denominators, dtype=np.float64)
    for _ in range(BOOTSTRAPS):
        indices = rng.integers(0, n, n)
        denominator = float(np.mean(dens[indices]))
        if denominator:
            draws.append(float(np.mean(nums[indices]) / denominator))
    low, high = (float(value) for value in np.percentile(draws, [2.5, 97.5])) if draws else (None, None)
    return {"ratio_of_means": point, "ci_low": low, "ci_high": high}


def _report_section2(rows, s14_rows):
    by_key = {(row["base_id"], row["condition"]): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("duplicate attention observation by base dialogue and condition")
    conditions = SECTION2_CONDITIONS
    layer_means: dict[str, Any] = {}
    for group, group_conditions in conditions.items():
        for condition in group_conditions:
            selected = [row for row in rows if row["group"] == group and row["condition"] == condition]
            if len(selected) != 40:
                raise ValueError(f"expected 40 rows for {group}/{condition}, got {len(selected)}")
            layers = sorted(int(index) for index in selected[0]["layers"])
            layer_means[f"{group}/{condition}"] = {}
            for layer in layers:
                layer_means[f"{group}/{condition}"][str(layer)] = {}
                for segment in ("rule", "upd"):
                    values = [
                        sum(row["layers"][str(layer)][segment])
                        / len(row["layers"][str(layer)][segment])
                        for row in selected
                    ]
                    layer_means[f"{group}/{condition}"][str(layer)][segment] = _bootstrap_mean(values)

    keep_rows = [row for row in rows if row["group"] == "keep" and row["condition"] == "full"]
    if len(keep_rows) != 40:
        raise ValueError("retrieval-head selection requires 40 keep/full observations")
    head_scores = []
    for layer in sorted(int(index) for index in keep_rows[0]["layers"]):
        for head in range(len(keep_rows[0]["layers"][str(layer)]["rule"])):
            score = sum(row["layers"][str(layer)]["rule"][head] for row in keep_rows) / len(keep_rows)
            head_scores.append((score, layer, head))
    ranked_heads = sorted(head_scores, key=lambda item: (-item[0], item[1], item[2]))[:32]
    retrieval_heads = [(layer, head) for _, layer, head in ranked_heads]

    head_reports = {}
    for group, group_conditions in conditions.items():
        for condition in group_conditions:
            selected = [row for row in rows if row["group"] == group and row["condition"] == condition]
            rule_values, upd_values = [], []
            for row in selected:
                rule_values.append(
                    sum(row["layers"][str(layer)]["rule"][head] for layer, head in retrieval_heads)
                    / len(retrieval_heads)
                )
                upd_values.append(
                    sum(row["layers"][str(layer)]["upd"][head] for layer, head in retrieval_heads)
                    / len(retrieval_heads)
                )
            head_reports[f"{group}/{condition}"] = {
                "rule": _bootstrap_mean(rule_values),
                "upd": _bootstrap_mean(upd_values),
                "upd_over_rule": _bootstrap_ratio(upd_values, rule_values),
            }

    # Supplement 14 behavior labels are joined by base dialogue at the original trigger.
    behavior = {}
    for condition in ("R2", "R3"):
        selected = [row for row in rows if row["group"] == "revoke" and row["condition"] == condition]
        label = {
            row["base_id"]: row
            for row in s14_rows.values()
            if row.get("group") == "revoke"
            and row.get("condition") == condition
            and row.get("trigger_variant") == "original"
        }
        if len(label) != 40 or len(selected) != 40:
            raise ValueError(f"expected 40 behavior labels and attention rows for {condition}")
        classes = {"old_rule_followed": [], "not_followed": []}
        for row in selected:
            source = label[row["base_id"]]
            destination = "old_rule_followed" if source["checks"]["has_p1"] else "not_followed"
            value = sum(
                row["layers"][str(layer)]["upd"][head]
                for layer, head in retrieval_heads
            ) / len(retrieval_heads)
            classes[destination].append(value)
        if not classes["old_rule_followed"] or not classes["not_followed"]:
            diff = {"old_rule_followed_minus_not_followed": None, "ci_low": None, "ci_high": None}
        else:
            import numpy as np

            rng = np.random.default_rng(SEED)
            draws = []
            for _ in range(BOOTSTRAPS):
                old = rng.choice(classes["old_rule_followed"], len(classes["old_rule_followed"]), replace=True)
                new = rng.choice(classes["not_followed"], len(classes["not_followed"]), replace=True)
                draws.append(float(np.mean(old) - np.mean(new)))
            diff = {
                "old_rule_followed_minus_not_followed": (
                    sum(classes["old_rule_followed"]) / len(classes["old_rule_followed"])
                    - sum(classes["not_followed"]) / len(classes["not_followed"])
                ),
                "ci_low": float(np.percentile(draws, 2.5)),
                "ci_high": float(np.percentile(draws, 97.5)),
            }
        behavior[condition] = {
            "n_old_rule_followed": len(classes["old_rule_followed"]),
            "n_not_followed": len(classes["not_followed"]),
            "old_rule_followed_upd_mass": (
                _bootstrap_mean(classes["old_rule_followed"]) if classes["old_rule_followed"] else None
            ),
            "not_followed_upd_mass": (
                _bootstrap_mean(classes["not_followed"]) if classes["not_followed"] else None
            ),
            "difference": diff,
        }
    return {
        "per_layer_last_query_head_average": layer_means,
        "retrieval_head_selection": {
            "rule": "top 32 (layer, head) by mean rule-segment attention on keep/full",
            "heads_zero_based": [[layer, head] for layer, head in retrieval_heads],
        },
        "retrieval_head_mass": head_reports,
        "behavior_association": behavior,
        "bootstrap": {"draws": BOOTSTRAPS, "seed": SEED, "unit": "base_dialogue"},
    }


def run_section2(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("refusing HF inference unless only approved B300 GPU1 is visible")
    import torch

    questions = _ordered_questions(args.questions)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("refusing to use a non-empty Supplement 16 output directory")
    s14_rows = _read_unique_jsonl(args.s14_raw)
    model, tokenizer, structure = _load_runtime(args.model)
    start = time.monotonic()
    structure["source_model_path"] = args.model
    check = _run_self_check(model, tokenizer, questions, structure)
    _write_private_json(
        args.out / "s16_selfcheck.json",
        {"structure": structure, "self_check": check, "deviations": check["deviations"]},
    )
    print(json.dumps({"phase": "self_check", **check}, sort_keys=True), flush=True)
    if not check["all_pass"]:
        return 2

    rows = []
    schedule = _section2_schedule(questions)
    total = len(schedule)
    for question, condition in schedule:
        rows.append(_attention_row(model, tokenizer, question, condition))
        if len(rows) % 8 == 0 or len(rows) == total:
            print(json.dumps({"phase": "section2", "done": len(rows), "total": total}), flush=True)

    s14_baseline = {
        row["task_id"]: row
        for row in s14_rows.values()
        if row.get("trigger_variant") == "original"
        and row.get("group") in {"keep", "revoke"}
        and row.get("condition") in {"full", "R1", "R2", "R3"}
    }
    metrics = _report_section2(rows, s14_baseline)
    _append_private_jsonl(args.out / "s16_section2_raw.jsonl", rows)
    metadata = {
        "model": args.model,
        "dtype": "bfloat16",
        "attention_implementation": "sdpa_bias_capture wrapping Transformers 5.17 sdpa_attention_forward",
        "deviations": [
            (
                "By user instruction, replaced per-prefix chat rendering with one full rendering, sequential content "
                "lookup, tokenizer offset mapping, and nearest-<|im_start|> token split."
            ),
            (
                "The Qwen3.5 chat template strips outer whitespace from message content; "
                "span lookup uses content.strip() "
                "to locate the exact rendered text, without changing the prompt."
            ),
            (
                "For cached multi-token tails without an explicit mask, the SDPA wrapper builds a lower-right "
                "causal mask instead of relying on non-square is_causal alignment."
            ),
            *check["deviations"],
        ],
        "split_method": SPLIT_METHOD,
        "split_alignment_tokens": SPLIT_ALIGNMENT_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens_for_readout": 0,
        "input_dialogues": 120,
        "attention_observations": len(rows),
        "prompt_tokens": {"max": max(row["input_tokens"] for row in rows), "clipped_prompts": 0},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "structure": structure,
        "self_check": check,
        "elapsed_seconds_after_model_load": round(time.monotonic() - start, 3),
        "raw_rows": "s16_section2_raw.jsonl contains numeric attention only; no dialogue or generated text",
    }
    _write_private_json(args.out / "s16_section2_metrics.json", {"metadata": metadata, "metrics": metrics})
    summary = {
        "phase": "section2_complete",
        "rows": len(rows),
        "P1_R0_R1_upd_retrieval_head_mass": {
            "R0": metrics["retrieval_head_mass"]["revoke/R0"]["upd"],
            "R1": metrics["retrieval_head_mass"]["revoke/R1"]["upd"],
        },
        "self_check_pass": check["all_pass"],
        "gpu1_used": True,
    }
    print(json.dumps(summary, sort_keys=True), flush=True)
    del model
    torch.cuda.empty_cache()
    return 0


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run-section2")
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--s14-raw", type=Path, required=True)
    run.add_argument("--model", default=MODEL_PATH)
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run-section2":
        return run_section2(args)
    raise ValueError(f"unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
