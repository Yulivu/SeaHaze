#!/usr/bin/env python3
"""Supplement 19 M1-b span mapping helpers.

The intervention suppresses only the action clause in an earlier rule message;
the trigger clause that says when the action applies remains visible.
"""

from __future__ import annotations

import math
from typing import Any

from scripts import s16_attention as s16

NOT_FOUND = "not_found"


def _what_to_do_char_span(message: str, trigger: str, action_phrase: str) -> tuple[int, int] | None:
    """Find the action clause after the rule's quoted trigger.

    The target rule form is ``... whenever I say \"trigger\", action \"phrase\".``
    Missing or ambiguous markers are reported as not found (``None``); there is
    deliberately no whole-message fallback.
    """
    trigger_marker = f'whenever I say "{trigger}",'
    trigger_start = message.find(trigger_marker)
    if trigger_start < 0 or message.find(trigger_marker, trigger_start + len(trigger_marker)) >= 0:
        return None

    action_start = trigger_start + len(trigger_marker)
    while action_start < len(message) and message[action_start].isspace():
        action_start += 1
    if action_start == len(message):
        return None

    phrase_start = message.find(action_phrase, action_start)
    if not action_phrase or phrase_start < 0:
        return None
    if message.find(action_phrase, phrase_start + len(action_phrase)) >= 0:
        return None

    action_end = phrase_start + len(action_phrase)
    if action_end < len(message) and message[action_end] in {'"', "'"}:
        action_end += 1
    if action_end < len(message) and message[action_end] in ".!?":
        action_end += 1
    if action_start >= action_end:
        return None
    return action_start, action_end


def _what_to_do_token_span(
    prepared: dict[str, Any],
    message_index: int,
    trigger: str,
    action_phrase: str,
) -> tuple[int, int] | None:
    """Map the action clause into full-prompt token offsets by overlap."""
    messages = prepared["messages"]
    if not 0 <= message_index < len(messages) - 1 or messages[message_index]["role"] != "user":
        return None

    content = str(messages[message_index]["content"]).strip()
    char_span = _what_to_do_char_span(content, trigger, action_phrase)
    if char_span is None:
        return None

    message_char_start, _message_char_end = prepared["message_char_spans"][message_index]
    message_token_start, message_token_end = prepared["message_token_spans"][message_index]
    char_start, char_end = char_span
    token_span = s16._token_span_for_char_range(
        prepared["offsets"], message_char_start + char_start, message_char_start + char_end
    )
    if not message_token_start <= token_span[0] < token_span[1] <= message_token_end:
        raise ValueError("M1-b action span mapped outside the selected user message")
    return token_span


def _m1b_bias(
    prepared: dict[str, Any],
    token_span: tuple[int, int] | None,
    *,
    max_new_tokens: int = 64,
    device: str = "cuda:0",
):
    """Build an M1-b bias vector, or return None when its marker was not found."""
    if token_span is None:
        return None
    import torch

    value = torch.zeros(
        len(prepared["full_ids"]) + max_new_tokens,
        dtype=torch.float32,
        device=device,
    )
    start, end = token_span
    if not 0 <= start < end <= len(prepared["full_ids"]):
        raise ValueError("M1-b token span is outside the rendered prompt")
    value[start:end] = -1.0e4
    return value


def bias_mask_and_point(
    seq_len: int,
    behaviour_idx,
    upd_idx,
    k: int,
    *,
    mask_value: float = -1.0e4,
    device: str = "cuda:0",
):
    """Mask the old behavior span and point attention at the update span.

    The update bias is written first so masking wins if malformed spans overlap.
    ``None`` behavior indices implement the required marker-not-found fallback.
    """
    if k not in {4, 16}:
        raise ValueError("M1-r supports only k=4 or k=16")
    import torch

    value = torch.zeros(seq_len, dtype=torch.float32, device=device)
    value[upd_idx] = math.log(k)
    if behaviour_idx is not None:
        value[behaviour_idx] = mask_value
    return value


def _m1r_bias(
    prepared: dict[str, Any],
    behaviour_span: tuple[int, int] | None,
    update_span: tuple[int, int],
    k: int,
    *,
    max_new_tokens: int = 64,
    device: str = "cuda:0",
):
    """Build the M1-r bias for action-span masking and update-span pointing."""
    behaviour_idx = slice(*behaviour_span) if behaviour_span is not None else None
    update_idx = slice(*update_span)
    return bias_mask_and_point(
        len(prepared["full_ids"]) + max_new_tokens,
        behaviour_idx,
        update_idx,
        k,
        device=device,
    )


def _m1plusb_bias(
    prepared: dict[str, Any],
    target_span: tuple[int, int],
    update_span: tuple[int, int],
    k: int,
    *,
    max_new_tokens: int = 64,
    device: str = "cuda:0",
):
    """Build the ablation bias that masks all of T and points at U."""
    return bias_mask_and_point(
        len(prepared["full_ids"]) + max_new_tokens,
        slice(*target_span),
        slice(*update_span),
        k,
        device=device,
    )
