from __future__ import annotations

import pytest

from scripts.s16_attention import (
    CTX,
    _check_span_contents,
    _complement_spans,
    _message_content_spans,
    _render_chat,
    _split_prefix_tail,
    _to_float_mask,
    _tokenize_with_offsets,
    sdpa_bias_capture,
)


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        rendered = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n"
        return [ord(char) for char in rendered] if tokenize else rendered

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        result = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result


def _prepared_spans(tokenizer, messages):
    full_text = _render_chat(tokenizer, messages, add_generation_prompt=True)
    full_ids, offsets = _tokenize_with_offsets(tokenizer, full_text)
    char_spans, token_spans = _message_content_spans(messages, full_text, offsets)
    return {
        "full_text": full_text,
        "full_ids": full_ids,
        "offsets": offsets,
        "message_char_spans": char_spans,
        "message_token_spans": token_spans,
        "span_method": "single_full_render_offsets",
    }


def test_full_render_offsets_map_sequential_and_repeated_message_content():
    tokenizer = CharacterTokenizer()
    messages = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "same"},
        {"role": "assistant", "content": "acknowledged"},
        {"role": "user", "content": "same"},
    ]
    prepared = _prepared_spans(tokenizer, messages)

    checks, audit = _check_span_contents(messages, prepared)

    assert checks == len(messages)
    assert audit["all_content_characters_mapped"]
    for message, (start, end) in zip(messages, prepared["message_char_spans"], strict=True):
        assert prepared["full_text"][start:end] == message["content"]


def test_prefix_tail_split_starts_at_nearest_message_delimiter():
    tokenizer = CharacterTokenizer()
    messages = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "earlier rule"},
        {"role": "assistant", "content": "acknowledged"},
        {"role": "user", "content": "current question"},
    ]
    prepared = _prepared_spans(tokenizer, messages)
    char_start = prepared["message_char_spans"][-1][0]
    token_start = prepared["message_token_spans"][-1][0]

    prefix, tail, split, delimiter_char = _split_prefix_tail(
        tokenizer,
        prepared["full_text"],
        prepared["full_ids"],
        prepared["offsets"],
        char_start,
        token_start,
    )

    assert prefix + tail == prepared["full_ids"]
    assert split == prepared["full_text"].rfind("<|im_start|>", 0, char_start)
    assert delimiter_char == split
    assert prepared["full_text"][delimiter_char : delimiter_char + len("<|im_start|>")] == "<|im_start|>"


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


def test_unmodified_cached_multi_token_sdpa_uses_lower_right_mask(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers.integrations.sdpa_attention as sdpa_module

    observed = {}

    def fake_sdpa(module, query, key, value, attention_mask, **kwargs):
        observed["mask"] = attention_mask
        observed["kwargs"] = kwargs
        return "captured"

    monkeypatch.setattr(sdpa_module, "sdpa_attention_forward", fake_sdpa)
    monkeypatch.setitem(CTX, "full_layers", set())
    monkeypatch.setitem(CTX, "bias", None)
    monkeypatch.setitem(CTX, "capture", False)
    query = torch.zeros((1, 2, 2, 4))
    key = torch.zeros((1, 2, 5, 4))
    value = torch.zeros_like(key)

    result = sdpa_bias_capture(object(), query, key, value, None)

    assert result == "captured"
    assert observed["mask"].shape == (1, 1, 2, 5)
    assert torch.isneginf(observed["mask"][0, 0, 0, 4])
    assert torch.isfinite(observed["mask"][0, 0, 0, :4]).all()
    assert torch.isfinite(observed["mask"][0, 0, 1]).all()
    assert observed["kwargs"]["is_causal"] is False
