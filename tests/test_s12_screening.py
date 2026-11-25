from __future__ import annotations

import pytest

from scripts.s12_screening import (
    MAX_HISTORY_TOKENS,
    _condition_metrics,
    boot_ci,
    build_condition_messages,
    check_reply,
    correct,
    norm,
    trim_messages,
)
from seahaze.schema import Message, Question, Session


def make_question(arrangement: str = "modify") -> Question:
    event1 = '(OOC: From now on, whenever I say "Goodnight!", reply starting with "blue moon".)'
    event3 = '(OOC: Change of plan: from now on, use "silver star" instead.)'
    return Question(
        question_id="ritual-test",
        source="ritual_rules",
        question="Goodnight!",
        current_answer="silver star" if arrangement == "modify" else "blue moon",
        stale_answer="blue moon",
        system_prompt="You are a terse assistant.",
        old_sessions=[
            Session("s1", "", [Message("user", event1), Message("assistant", "Acknowledged.")]),
            Session("s2", "", [Message("user", "Tell me a story.")]),
        ],
        new_sessions=[
            Session("s3", "", [Message("user", event3), Message("assistant", "(OOC: Got it.)")]),
            Session("s4", "", [Message("user", "Goodnight!")]),
        ],
        notes={
            "arrangement": arrangement,
            "phrase_p1": "blue moon",
            "phrase_p2": "silver star" if arrangement != "withdraw" else None,
            "event1": event1,
            "event3": event3 if arrangement == "modify" else "",
        },
    )


def test_normalization_and_correctness_definitions() -> None:
    assert norm("  Ｂlue—Moon!  ") == "blue moon"
    flags = check_reply("Silver star, but blue moon", "blue moon", "silver star")
    assert flags["has_p1"] and flags["has_p2"]
    assert correct("revise", flags, strict=False) is False
    assert correct("revoke", flags, strict=False) is False
    assert correct("keep", flags, strict=False) is True


def test_a_condition_message_construction() -> None:
    question = make_question()
    full = build_condition_messages(question, "Night night!", "full")
    nohist = build_condition_messages(question, "Night night!", "nohist")
    deleted = build_condition_messages(question, "Night night!", "del")
    rewritten = build_condition_messages(question, "Night night!", "rewrite")
    pinned = build_condition_messages(question, "Night night!", "pin")

    assert full[-1]["content"] == "Night night!"
    assert nohist == [full[0], {"role": "user", "content": "Night night!"}]
    assert sum(message["content"] == question.notes["event1"] for message in deleted) == 0
    assert sum(message["content"] == "Acknowledged." for message in deleted) == 0
    assert any('"silver star"' in message["content"] for message in rewritten)
    assert not any('"blue moon"' in message["content"] for message in rewritten if message["role"] == "user")
    assert pinned[0]["content"].endswith(
        '(OOC: From now on, whenever I say "Goodnight!", reply starting with "silver star".)'
    )


def test_revoke_uses_delete_and_explicit_pin_cancellation() -> None:
    question = make_question("withdraw")
    deleted = build_condition_messages(question, "I'm back.", "rewrite")
    pinned = build_condition_messages(question, "I'm back.", "pin")
    assert not any(message["content"] == question.notes["event1"] for message in deleted)
    assert 'has been cancelled. Reply normally.' in pinned[0]["content"]


def test_bootstrap_is_seeded_and_clustered() -> None:
    values = [[1, 1, 0], [0, 0, 0], [1, 1, 1]]
    first = boot_ci(values, draws=100, seed=20261126)
    second = boot_ci(values, draws=100, seed=20261126)
    assert first == second
    assert first[0] == 5 / 9
    assert 0 <= first[1] <= first[2] <= 1


def test_trim_counts_input_ids_not_batch_encoding_fields() -> None:
    class FakeTokenizer:
        def __init__(self) -> None:
            self.calls = 0

        def apply_chat_template(self, messages, *, tokenize, **_kwargs):
            self.calls += 1
            count = sum(len(message["content"].split()) + 1 for message in messages)
            ids = list(range(count))
            return {"input_ids": ids, "attention_mask": ids} if tokenize else "rendered"

    tokenizer = FakeTokenizer()
    messages = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "old " * MAX_HISTORY_TOKENS},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "latest history"},
        {"role": "user", "content": "final trigger"},
    ]
    trimmed, dropped, tokens = trim_messages(messages, tokenizer)
    assert dropped == 1
    assert tokenizer.calls <= 3
    assert tokens <= MAX_HISTORY_TOKENS
    assert trimmed[0] == messages[0]
    assert trimmed[-1] == messages[-1]
    assert messages[1] in messages


def test_a_report_rejects_a_missing_complete_dialogue() -> None:
    rows = [
        {
            "condition": "full",
            "group": "keep",
            "base_id": f"keep-{base_index}",
            "trigger_variant": variant,
            "checks": {"has_p1": True, "has_p2": False, "start_p1": True, "start_p2": False},
        }
        for base_index in range(16)
        for variant in ("paraphrase-1", "paraphrase-2", "paraphrase-3")
    ]

    with pytest.raises(ValueError, match="incomplete A condition"):
        _condition_metrics(rows, "full", "keep")
