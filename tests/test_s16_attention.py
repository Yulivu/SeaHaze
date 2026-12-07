from __future__ import annotations

from types import SimpleNamespace

import pytest

import scripts.s16_attention as s16_attention
from scripts.s16_attention import (
    CTX,
    SECTION2_CONDITIONS,
    SPLIT_ALIGNMENT_TOKENS,
    _check_span_contents,
    _complement_spans,
    _condition_messages,
    _message_content_spans,
    _message_query_span,
    _render_chat,
    _section2_schedule,
    _split_before_message,
    _to_float_mask,
    _tokenize_with_offsets,
    _validate_aligned_prefix,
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
    prefix, tail, split_index, _, delimiter_token = _split_before_message(
        tokenizer,
        full_text,
        full_ids,
        offsets,
        char_spans[-1][0],
        token_spans[-1][0],
    )
    return {
        "full_text": full_text,
        "full_ids": full_ids,
        "offsets": offsets,
        "message_char_spans": char_spans,
        "message_token_spans": token_spans,
        "prefix_ids": prefix,
        "tail_ids": tail,
        "split_index": split_index,
        "delimiter_token_index": delimiter_token,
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


def test_prefix_tail_split_floors_nearest_message_delimiter_to_64():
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

    prefix, tail, split, delimiter_char, delimiter_token = _split_before_message(
        tokenizer,
        prepared["full_text"],
        prepared["full_ids"],
        prepared["offsets"],
        char_start,
        token_start,
    )

    assert prefix + tail == prepared["full_ids"]
    assert delimiter_char == prepared["full_text"].rfind("<|im_start|>", 0, char_start)
    assert split == SPLIT_ALIGNMENT_TOKENS * (delimiter_token // SPLIT_ALIGNMENT_TOKENS)
    assert split % SPLIT_ALIGNMENT_TOKENS == 0
    assert split <= delimiter_token < split + SPLIT_ALIGNMENT_TOKENS
    assert prepared["full_text"][delimiter_char : delimiter_char + len("<|im_start|>")] == "<|im_start|>"


def test_same_aligned_split_helper_can_target_an_update_message():
    tokenizer = CharacterTokenizer()
    messages = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "earlier rule"},
        {"role": "assistant", "content": "acknowledged"},
        {"role": "user", "content": "update instruction"},
        {"role": "assistant", "content": "got it"},
        {"role": "user", "content": "current question"},
    ]
    prepared = _prepared_spans(tokenizer, messages)
    update_char_start = prepared["message_char_spans"][3][0]
    update_token_start = prepared["message_token_spans"][3][0]

    prefix, tail, split, delimiter_char, delimiter_token = _split_before_message(
        tokenizer,
        prepared["full_text"],
        prepared["full_ids"],
        prepared["offsets"],
        update_char_start,
        update_token_start,
    )

    assert prefix + tail == prepared["full_ids"]
    assert delimiter_char == prepared["full_text"].rfind("<|im_start|>", 0, update_char_start)
    assert split == SPLIT_ALIGNMENT_TOKENS * (delimiter_token // SPLIT_ALIGNMENT_TOKENS)
    assert split <= delimiter_token < split + SPLIT_ALIGNMENT_TOKENS

    prepared["prefix_ids"] = prefix
    prepared["tail_ids"] = tail
    prepared["split_index"] = split
    prepared["delimiter_token_index"] = delimiter_token
    query_start, query_end = _message_query_span(tokenizer, prepared, 3)
    absolute_start = prepared["split_index"] + query_start
    absolute_end = prepared["split_index"] + query_end
    message_start = prepared["full_text"].rfind("<|im_start|>", 0, update_char_start)
    message_end = prepared["full_text"].find("<|im_end|>", prepared["message_char_spans"][3][1])
    assert "".join(chr(token) for token in prepared["full_ids"][absolute_start:absolute_end]) == prepared[
        "full_text"
    ][message_start : message_end + len("<|im_end|>")]


def test_complement_spans_cover_unassigned_tokens_only():
    assigned = [(1, 3), (5, 6), (8, 8)]

    complement = _complement_spans(10, assigned)

    covered = [False] * 10
    for start, end in [*assigned, *complement]:
        for index in range(start, end):
            assert not covered[index]
            covered[index] = True
    assert all(covered)


def test_split_execution_requires_a_64_token_aligned_prefix():
    _validate_aligned_prefix(list(range(SPLIT_ALIGNMENT_TOKENS)))

    with pytest.raises(ValueError, match="positive multiple of 64"):
        _validate_aligned_prefix(list(range(SPLIT_ALIGNMENT_TOKENS + 1)))


def test_s0_uses_the_unmodified_baseline_update(monkeypatch):
    monkeypatch.setattr(s16_attention, "_original_trigger", lambda question: "trigger")
    monkeypatch.setattr(s16_attention, "build_wording_messages", lambda question, trigger, condition: condition)

    assert _condition_messages(object(), "S0") == "full"


def test_section2_excludes_revise_group_and_schedules_200_observations():
    assert SECTION2_CONDITIONS["revise"] == ()
    questions = [
        SimpleNamespace(notes={"arrangement": arrangement})
        for arrangement in ("hold", "modify", "withdraw")
        for _ in range(40)
    ]

    schedule = _section2_schedule(questions)

    assert len(schedule) == 200
    assert sum(condition == "full" for _, condition in schedule) == 40
    assert sum(condition.startswith("R") for _, condition in schedule) == 160
    assert not any(question.notes["arrangement"] == "modify" for question, _ in schedule)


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

    result = sdpa_bias_capture(SimpleNamespace(layer_idx=0), query, key, value, None)

    assert result == "captured"
    assert observed["mask"].shape == (1, 1, 2, 5)
    assert torch.isneginf(observed["mask"][0, 0, 0, 4])
    assert torch.isfinite(observed["mask"][0, 0, 0, :4]).all()
    assert torch.isfinite(observed["mask"][0, 0, 1]).all()
    assert observed["kwargs"]["is_causal"] is False


def test_vsteer_scales_selected_cached_values_with_a_overlap_priority(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers.integrations.sdpa_attention as sdpa_module

    observed = {}

    def fake_sdpa(module, query, key, value, attention_mask, **kwargs):
        observed["value"] = value
        return "captured"

    monkeypatch.setattr(sdpa_module, "sdpa_attention_forward", fake_sdpa)
    monkeypatch.setitem(CTX, "full_layers", {0})
    monkeypatch.setitem(CTX, "bias", None)
    monkeypatch.setitem(CTX, "capture", False)
    monkeypatch.setitem(CTX, "vsteer_capture", False)
    monkeypatch.setitem(CTX, "vsteer_heads", {0: [0]})
    monkeypatch.setitem(CTX, "vsteer_a_mask", torch.tensor([True, True, False]))
    monkeypatch.setitem(CTX, "vsteer_b_mask", torch.tensor([False, True, True]))
    monkeypatch.setitem(CTX, "vsteer_gamma_a", 2.5)
    monkeypatch.setitem(CTX, "vsteer_gamma_b", 0.75)
    query = torch.zeros((1, 2, 3, 4))
    key = torch.zeros((1, 2, 3, 4))
    value = torch.ones((1, 2, 3, 4))

    result = sdpa_bias_capture(SimpleNamespace(layer_idx=0), query, key, value, None)

    assert result == "captured"
    scaled = observed["value"]
    assert torch.allclose(scaled[0, 0, :2], torch.full((2, 4), 3.5))
    assert torch.allclose(scaled[0, 0, 2], torch.full((4,), 0.25))
    assert torch.equal(scaled[:, 1], value[:, 1])


def test_head_specific_last_query_bias_is_differentiable():
    import torch

    module = SimpleNamespace(layer_idx=0, scaling=0.5)
    query = torch.randn(1, 4, 2, 2)
    key = torch.randn(1, 2, 3, 2)
    value = torch.randn(1, 2, 3, 2)
    head_bias = torch.zeros(4, 3, requires_grad=True)
    CTX.update(
        bias=None,
        head_bias={0: head_bias},
        capture=False,
        capture_logit_spans=None,
        logit_store=None,
        full_layers={0},
    )
    try:
        output, weights = sdpa_bias_capture(
            module,
            query,
            key,
            value,
            None,
            scaling=0.5,
        )
        output.sum().backward()
    finally:
        CTX.update(head_bias=None)

    assert weights is None
    assert output.shape == (1, 2, 4, 2)
    assert head_bias.grad is not None


def test_capture_logit_spans_returns_per_head_logsumexp(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers.integrations.sdpa_attention as sdpa_module

    monkeypatch.setattr(sdpa_module, "sdpa_attention_forward", lambda *args, **kwargs: "captured")
    CTX.update(
        bias=None,
        head_bias=None,
        capture=False,
        capture_logit_spans={
            "p0": {"current": [(0, 1)], "old": [(2, 3)]}
        },
        logit_store={},
        full_layers={0},
    )
    try:
        sdpa_bias_capture(
            SimpleNamespace(layer_idx=0, scaling=0.5),
            torch.randn(1, 2, 2, 4),
            torch.randn(1, 2, 3, 4),
            torch.randn(1, 2, 3, 4),
            None,
            scaling=0.5,
        )
        stored = CTX["logit_store"][0]["p0"]
        assert stored["current"].shape == (2,)
        assert stored["old"].shape == (2,)
    finally:
        CTX.update(capture_logit_spans=None, logit_store=None)


def test_capture_can_restrict_queries_to_one_rendered_message(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers.integrations.sdpa_attention as sdpa_module

    probabilities = torch.arange(18, dtype=torch.float32).reshape(1, 2, 3, 3)
    monkeypatch.setattr(s16_attention, "torch_softmax_attention", lambda *args: probabilities)
    monkeypatch.setattr(sdpa_module, "sdpa_attention_forward", lambda *args, **kwargs: "captured")
    store = {}
    monkeypatch.setitem(CTX, "full_layers", {7})
    monkeypatch.setitem(CTX, "module_layer_ids", {})
    monkeypatch.setitem(CTX, "bias", None)
    monkeypatch.setitem(CTX, "capture", True)
    monkeypatch.setitem(CTX, "capture_query_span", (1, 3))
    monkeypatch.setitem(CTX, "spans", {"message": (0, 3)})
    monkeypatch.setitem(CTX, "store", store)
    query = torch.zeros((1, 2, 3, 4))
    key = torch.zeros((1, 2, 3, 4))

    result = sdpa_bias_capture(
        SimpleNamespace(layer_idx=7), query, key, key, torch.zeros((1, 1, 3, 3))
    )

    assert result == "captured"
    assert store[7].shape == (2, 2, 1)
    assert store[7][:, :, 0].tolist() == [[12.0, 21.0], [39.0, 48.0]]
