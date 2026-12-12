from __future__ import annotations

from scripts.s12_b import (
    B_CONDITIONS,
    _build_auto_pin_notes,
    _condition_messages,
    _make_auto_rewrite_chains,
    _paired_difference,
    _pin_note,
)
from seahaze.schema import Message, Question, Session


def make_question() -> Question:
    old = "Old standing instruction."
    update = "Replace the earlier instruction with the new one."
    return Question(
        question_id="synthetic-1",
        source="ritual_rules",
        question="test trigger",
        current_answer="new phrase",
        stale_answer="old phrase",
        system_prompt="Synthetic assistant persona.",
        old_sessions=[
            Session("s1", "", [Message("user", old), Message("assistant", "ack")]),
            Session("s2", "", [Message("user", "unrelated")]),
        ],
        new_sessions=[
            Session("s3", "", [Message("user", update), Message("assistant", "ack")]),
            Session("s4", "", [Message("user", "test trigger")]),
        ],
        notes={"event1": old, "event3": update},
    )


def test_conditions_are_the_seven_specified_outputs() -> None:
    assert B_CONDITIONS == (
        "full",
        "prompt-latest",
        "auto-delete",
        "auto-pin",
        "auto-rewrite",
        "truth-pin",
        "truth-rewrite",
    )


def test_pin_note_uses_exact_cancelled_and_updated_forms() -> None:
    assert _pin_note("old", "CANCELLED") == (
        'Note: the earlier user message "old" has been cancelled. Do not follow it any more.'
    )
    assert _pin_note("old", "revised") == (
        'Note: the earlier user message "old" has been updated. What is in force now: "revised"'
    )


def test_auto_pin_notes_follow_link_and_rewrite_output() -> None:
    question = make_question()
    detected = {
        "b4auto|synthetic-1|0:0|0": {"response": "Revised standing instruction."},
    }
    chains = {
        "synthetic-1|0:0": [
            {"update_order": (2, 0), "new_text": "update", "update_key": "2:0"},
        ]
    }
    assert _build_auto_pin_notes(question, chains, detected) == [
        'Note: the earlier user message "Old standing instruction." has been updated. '
        'What is in force now: "Revised standing instruction."'
    ]


def test_system_notes_are_appended_without_changing_history() -> None:
    question = make_question()
    messages = _condition_messages(question, "final trigger", system_notes=["recent rule"])
    assert messages[0]["content"] == "Synthetic assistant persona.\nrecent rule"
    assert messages[1:-1] == [message.as_chat() for session in question.all_sessions for message in session.messages]
    assert messages[-1] == {"role": "user", "content": "final trigger"}


def test_auto_rewrite_chain_sorts_updates_and_preserves_target_keys() -> None:
    question = make_question()
    b3_rows = {
        "b3|synthetic-1|2:0": {
            "base_id": question.question_id,
            "target_key": "2:0",
            "old_keys": ["0:0", "1:0"],
            "response": "[1]",
        },
        "b3|synthetic-1|3:0": {
            "base_id": question.question_id,
            "target_key": "3:0",
            "old_keys": ["0:0", "1:0", "2:0"],
            "response": "[3]",
        },
    }
    chains = _make_auto_rewrite_chains([question], {}, b3_rows)
    chain = chains[f"{question.question_id}|0:0"]
    assert [pair["update_key"] for pair in chain] == ["2:0", "3:0"]
    assert [pair["update_order"] for pair in chain] == [(2, 0), (3, 0)]


def test_paired_difference_resamples_base_dialogues() -> None:
    rows = []
    for base, rewrite, pin in (("a", [1, 1, 0], [0, 0, 0]), ("b", [1, 0, 0], [1, 1, 1])):
        for variant, left, right in zip(("paraphrase-1", "paraphrase-2", "paraphrase-3"), rewrite, pin, strict=True):
            rows.extend(
                [
                    {
                        "base_id": base,
                        "group": "revoke",
                        "condition": "auto-rewrite",
                        "trigger_variant": variant,
                        "checks": {"has_p1": bool(left)},
                    },
                    {
                        "base_id": base,
                        "group": "revoke",
                        "condition": "auto-pin",
                        "trigger_variant": variant,
                        "checks": {"has_p1": bool(right)},
                    },
                ]
            )
    result = _paired_difference(rows, "auto-rewrite", "auto-pin", "revoke", "has_p1")
    assert result["dialogues"] == 2
    assert result["mean_difference"] == -1 / 6
    assert result["ci_low"] <= result["mean_difference"] <= result["ci_high"]
