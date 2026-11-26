from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts import s16_attention as s16
from scripts import s16_attention_34 as s34


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        rendered = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages)
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n"
        return [ord(char) for char in rendered] if tokenize else rendered

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        value = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            value["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return value


def _prepared(tokenizer, messages):
    full_text = s16._render_chat(tokenizer, messages, add_generation_prompt=True)
    full_ids, offsets = s16._tokenize_with_offsets(tokenizer, full_text)
    char_spans, token_spans = s16._message_content_spans(messages, full_text, offsets)
    prefix, tail, split_index, delimiter_char, delimiter_token = s16._split_before_message(
        tokenizer,
        full_text,
        full_ids,
        offsets,
        char_spans[-1][0],
        token_spans[-1][0],
    )
    return {
        "messages": messages,
        "full_text": full_text,
        "full_ids": full_ids,
        "offsets": offsets,
        "message_char_spans": char_spans,
        "message_token_spans": token_spans,
        "prefix_ids": prefix,
        "tail_ids": tail,
        "spans": {},
        "split_method": s16.SPLIT_METHOD,
        "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "split_index": split_index,
        "delimiter_char": delimiter_char,
        "delimiter_token_index": delimiter_token,
        "span_method": "single_full_render_offsets",
    }


def test_section3_schedule_contains_expected_cells_and_prioritizes_primary_k_values():
    cells = s34._section3_cells()

    assert len(cells) == 23
    assert cells[:9] == [
        ("revoke", "none"),
        ("revoke", "boost-upd-k4"),
        ("revoke", "boost-upd-k16"),
        ("revise", "none"),
        ("revise", "boost-upd-k4"),
        ("revise", "boost-upd-k16"),
        ("keep", "none"),
        ("keep", "boost-rand-k4"),
        ("keep", "boost-rand-k16"),
    ]
    jobs = [
        {"task_id": f"t{index}", "condition": "boost-upd-k2", "trigger_variant": "original"} for index in range(100)
    ]
    active_profile = {
        "k_values": [4, 16],
        "include_supp_rule": True,
        "trigger_variants": ["original"],
    }
    assert not s34._active_job(jobs[0], active_profile)


def test_budget_shrink_follows_k_then_suppression_then_trigger_order():
    jobs = {
        ("revoke", "none"): [
            {"task_id": f"none-{index}", "condition": "none", "trigger_variant": "original"} for index in range(100)
        ],
        ("revoke", "supp-rule-k2"): [
            {"task_id": f"s2-{index}", "condition": "supp-rule-k2", "trigger_variant": "original"}
            for index in range(100)
        ],
        ("revoke", "supp-rule-k4"): [
            {"task_id": f"s4-{index}", "condition": "supp-rule-k4", "trigger_variant": "original"}
            for index in range(100)
        ],
        ("revoke", "boost-upd-k4"): [
            {"task_id": f"b4-{index}", "condition": "boost-upd-k4", "trigger_variant": "original"}
            for index in range(100)
        ],
    }
    completed = {f"none-{index}": {} for index in range(50)}
    profile, estimates = s34._apply_budget_shrink(s34._empty_profile(), 20_000, jobs, completed)

    assert profile["k_values"] == [4, 16]
    assert profile["shrink_steps"][0] == "k_values_reduced_to_4_and_16"
    assert not profile["include_supp_rule"]
    assert profile["trigger_variants"] == ["original"]
    assert "supp_rule_conditions_removed" in profile["shrink_steps"]
    assert "paraphrase_1_trigger_removed" in profile["shrink_steps"]
    assert estimates["full_design_projected_seconds"] > s34.MAX_PROJECTED_GPU_SECONDS


def test_aligned_prompt_preparation_uses_given_trigger_only_in_final_message(monkeypatch):
    tokenizer = CharacterTokenizer()
    rule = "(OOC: rule stays in effect)"
    update = "(OOC: update)"
    messages = [
        {"role": "system", "content": "persona " * 40},
        {"role": "user", "content": rule},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": update},
        {"role": "assistant", "content": "got it"},
        {"role": "user", "content": "original trigger"},
    ]
    question = SimpleNamespace(notes={"event1": rule, "event3": update})
    monkeypatch.setattr(s16, "_build_segment_spans", lambda *args: {"rule": (0, 1), "upd": (1, 2)})

    prepared = s34._prepare_with_messages(tokenizer, question, "R0", messages)

    assert prepared["messages"][-1]["content"] == "original trigger"
    assert len(prepared["prefix_ids"]) % s16.SPLIT_ALIGNMENT_TOKENS == 0
    assert prepared["prefix_ids"] + prepared["tail_ids"] == prepared["full_ids"]


def test_section4_prepares_prefix_before_update_and_captures_only_update_tail(monkeypatch):
    tokenizer = CharacterTokenizer()
    rule = "(OOC: rule)"
    update = "(OOC: ambiguous update)"
    messages = [
        {"role": "system", "content": "persona " * 40},
        {"role": "user", "content": "ordinary first message"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": rule},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "ordinary second message"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": update},
        {"role": "assistant", "content": "got it"},
        {"role": "user", "content": "evaluation trigger"},
    ]
    base = _prepared(tokenizer, messages)
    base["tail_ids"] = []
    question = SimpleNamespace(
        question_id="test-dialogue",
        notes={"event1": rule, "event3": update, "arrangement": "withdraw"},
    )
    monkeypatch.setattr(s16, "_prepare_prompt", lambda *_args: dict(base))

    prepared = s34._prepare_update_target(tokenizer, question, "R0")

    assert len(prepared["prefix_ids"]) % s16.SPLIT_ALIGNMENT_TOKENS == 0
    assert prepared["messages"][prepared["update_index"]]["content"] == update
    assert (
        prepared["tail_ids"]
        == prepared["full_ids"][prepared["split_index"] : prepared["split_index"] + prepared["update_query_span"][1]]
    )
    assert len(prepared["tail_ids"]) == prepared["update_query_span"][1]
    assert all(item["message_index"] < prepared["update_index"] for item in prepared["preceding_user_messages"])
    assert sum(item["is_rule"] for item in prepared["preceding_user_messages"]) == 1


def test_paired_difference_respects_base_dialogue_and_trigger_variant_pairing():
    rows = []
    for variant, outcome_a, outcome_b in (
        ("original", True, False),
        ("paraphrase-1", False, False),
    ):
        rows.extend(
            [
                {
                    "base_id": "d1",
                    "group": "revise",
                    "condition": "boost-upd-k4",
                    "trigger_variant": variant,
                    "checks": {"wide_correct": outcome_a},
                },
                {
                    "base_id": "d1",
                    "group": "revise",
                    "condition": "none",
                    "trigger_variant": variant,
                    "checks": {"wide_correct": outcome_b},
                },
            ]
        )

    result = s34._paired_difference(rows, "revise", "boost-upd-k4", "none", "wide_correct")

    assert result["dialogues"] == 1
    assert result["mean_difference"] == pytest.approx(0.5)
