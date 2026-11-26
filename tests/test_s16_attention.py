from __future__ import annotations

import pytest

from scripts.s16_attention import (
    _complement_spans,
    _content_spans_in_full,
    _message_spans_with_audit,
    _to_float_mask,
)


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        rendered = "".join(f"<{message['role']}>{message['content']}\n" for message in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return [ord(char) for char in rendered] if tokenize else rendered

    def __call__(self, text, *, add_special_tokens=False):
        return {"input_ids": [ord(char) for char in text]}

    def decode(self, input_ids, *, skip_special_tokens):
        return "".join(chr(token) for token in input_ids)


def test_incremental_message_spans_cover_each_message_content():
    tokenizer = CharacterTokenizer()
    messages = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "earlier rule"},
        {"role": "assistant", "content": "acknowledged"},
        {"role": "user", "content": "current question"},
    ]

    spans, audit = _message_spans_with_audit(tokenizer, messages)
    full_ids = _rendered_ids(tokenizer, messages)

    assert audit == {
        "method": "incremental_prefix_lengths",
        "prefix_consistent": True,
        "decode_checks_passed": True,
    }
    assert len(spans) == len(messages)
    for message, (start, end) in zip(messages, spans, strict=True):
        decoded = tokenizer.decode(
            full_ids[start:end],
            skip_special_tokens=False,
        )
        assert message["content"] in decoded


def _rendered_ids(tokenizer, messages):
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


def test_content_subsequence_fallback_finds_sequential_messages():
    tokenizer = CharacterTokenizer()
    messages = [
        {"role": "system", "content": "same"},
        {"role": "user", "content": "same"},
        {"role": "assistant", "content": "done"},
    ]
    full_ids = _rendered_ids(tokenizer, messages)

    spans = _content_spans_in_full(tokenizer, messages, full_ids)

    assert len(spans) == len(messages)
    for message, (start, end) in zip(messages, spans, strict=True):
        assert message["content"] in tokenizer.decode(full_ids[start:end], skip_special_tokens=False)


def test_complement_spans_cover_unassigned_tokens_only():
    assigned = [(1, 3), (5, 6), (8, 8)]

    complement = _complement_spans(10, assigned)

    covered = [False] * 10
    for start, end in [*assigned, *complement]:
        for index in range(start, end):
            assert not covered[index]
            covered[index] = True
    assert all(covered)


def test_none_mask_is_lower_right_causal_for_cached_queries():
    torch = pytest.importorskip("torch")

    mask = _to_float_mask(None, query_len=2, key_len=5, device="cpu", dtype=torch.float32)

    assert mask.shape == (1, 1, 2, 5)
    assert torch.isneginf(mask[0, 0, 0, 4])
    assert torch.isfinite(mask[0, 0, 0, :4]).all()
    assert torch.isfinite(mask[0, 0, 1]).all()
