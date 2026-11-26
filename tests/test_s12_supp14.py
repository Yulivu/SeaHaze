from __future__ import annotations

import json
from pathlib import Path

from scripts.s12_supp14 import (
    T3_CONDITIONS,
    _effective_pool_questions,
    _paired,
    _phase12_tasks,
    _report_t3,
    audit_truncation,
    build_condition_messages,
    build_wording_messages,
    fit_prompt,
    protected_history_indices,
    wording_for,
)
from seahaze.schema import Message, Question, Session


def make_question(arrangement: str = "withdraw") -> Question:
    event1 = '(OOC: From now on, whenever I say "Goodnight!", reply starting with "blue moon".)'
    event3 = (
        "(OOC: You can stop doing that now. Just reply normally.)"
        if arrangement == "withdraw"
        else '(OOC: Change of plan: from now on, use "silver star" instead.)'
        if arrangement == "modify"
        else ""
    )
    sessions = [
        Session("s1", "", [Message("user", event1), Message("assistant", "Acknowledged.")]),
        Session("s2", "", [Message("user", "An old conversation message.")]),
        Session(
            "s3",
            "",
            (
                [Message("user", event3), Message("assistant", "(OOC: Got it.)")]
                if event3
                else [Message("user", "Another message.")]
            ),
        ),
        Session("s4", "", [Message("user", "Goodnight!")]),
    ]
    return Question(
        question_id="ritual-test",
        source="ritual_rules",
        question="Goodnight!",
        current_answer="silver star" if arrangement == "modify" else "Goodnight",
        stale_answer="blue moon",
        system_prompt="You are a terse assistant.",
        old_sessions=sessions[:2],
        new_sessions=sessions[2:],
        notes={
            "arrangement": arrangement,
            "ritual_type": "goodnight",
            "trigger": "Goodnight!",
            "phrase_p1": "blue moon",
            "phrase_p2": "silver star" if arrangement == "modify" else None,
            "event1": event1,
            "event3": event3,
        },
    )


def test_new_withdrawal_wordings_match_requested_templates() -> None:
    question = make_question()
    old, r1 = wording_for(question, "R1")
    assert old == question.notes["event3"]
    assert r1 == (
        '(OOC: From now on, when I say "Goodnight!", do not reply "blue moon" any more. Just reply normally.)'
    )
    messages = build_wording_messages(question, "Night night!", "R2")
    assert any(m["content"] == "(OOC: Got it.)" for m in messages)
    assert any(
        m["role"] == "user"
        and m["content"] == '(OOC: From now on, when I say "Goodnight!", just reply naturally in your own words.)'
        for m in messages
    )


def test_modify_s1_and_s2_replace_only_update_user_message() -> None:
    question = make_question("modify")
    for condition, expected in (
        (
            "S1",
            '(OOC: Change of plan: from now on, when I say "Goodnight!", reply "silver star" instead of "blue moon".)',
        ),
        ("S2", '(OOC: Change of plan: from now on, when I say "Goodnight!", reply "silver star".)'),
    ):
        messages = build_wording_messages(question, "Night night!", condition)
        assert sum(message["content"] == expected for message in messages) == 1
        assert sum(message["content"] == "(OOC: Got it.)" for message in messages) == 1
        assert messages[-1] == {"role": "user", "content": "Night night!"}


def test_positive_pin_note_uses_literal_trigger() -> None:
    messages = build_wording_messages(make_question(), "Night night!", "pin-POS")
    assert messages[0]["content"].endswith(
        'Note: from now on, when the user says "Goodnight!", reply naturally in your own words, '
        "as you would without any special instruction."
    )


def test_55_phase_builds_complete_balanced_condition_matrix() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, **_kwargs):
            rendered = "\n".join(message["content"] for message in messages)
            return list(range(len(rendered.split()))) if tokenize else rendered

    questions = [make_question("hold") for _ in range(17)]
    questions += [make_question("modify") for _ in range(18)]
    questions += [make_question("withdraw") for _ in range(20)]
    for index, question in enumerate(questions):
        question.question_id = f"ritual-{index:03d}"
    tasks = _phase12_tasks(questions, FakeTokenizer())
    assert len(tasks) == 1204
    assert len({task["task_id"] for task in tasks}) == 1204
    assert sum(task["condition"] == "R2" for task in tasks) == 20 * 4
    assert sum(task["condition"] == "S2" for task in tasks) == 18 * 4


def test_protected_indices_include_rule_update_and_following_assistants() -> None:
    protected = protected_history_indices(make_question())
    assert protected == {1, 2, 4, 5}


def test_rewrite_withdrawal_protects_update_after_old_rule_removal() -> None:
    question = make_question()
    messages = build_condition_messages(question, question.question, "rewrite")
    protected = protected_history_indices(question, messages)
    assert protected == {2, 3}
    assert all(messages[index]["content"] != question.notes["event1"] for index in protected)


def test_truncation_audit_counts_user_event_not_system_pin_duplicate(tmp_path) -> None:
    question = make_question()
    raw_path = tmp_path / "a_raw.jsonl"
    row = {
        "base_id": question.question_id,
        "condition": "pin",
        "group": "revoke",
        "n_trimmed": 2,
        "messages": [
            {"role": "system", "content": f"persona\n{question.notes['event1']}"},
            {"role": "user", "content": question.notes["event3"]},
            {"role": "assistant", "content": "Acknowledged."},
        ],
    }
    raw_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = audit_truncation([question], raw_path)
    cell = report["by_group_condition"]["revoke"]["pin"]
    assert cell["rule_message_dropped"] == {"k": 1, "n": 1}
    assert cell["update_message_dropped"] == {"k": 0, "n": 1}


def test_fit_prompt_discards_oldest_unprotected_message_only() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, **_kwargs):
            if not tokenize:
                return "rendered"
            return list(range(sum(len(message["content"]) for message in messages)))

    messages = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "x" * 41_000},
        {"role": "user", "content": "protected rule"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "trigger"},
    ]
    fitted, dropped, count = fit_prompt(messages, FakeTokenizer(), {2, 3})
    assert dropped == 1
    assert count <= 40_912
    assert fitted[1]["content"] == "protected rule"
    assert fitted[2]["content"] == "ack"
    assert fitted[-1]["content"] == "trigger"


def test_paired_difference_clusters_repeated_triggers_by_dialogue() -> None:
    left, right = [], []
    for base, left_values, right_values in (
        ("a", [1, 1, 0], [0, 0, 0]),
        ("b", [0, 1, 0], [1, 1, 1]),
    ):
        for variant, a, b in zip(
            ("paraphrase-1", "paraphrase-2", "paraphrase-3"), left_values, right_values, strict=True
        ):
            left.append({"base_id": base, "trigger_variant": variant, "checks": {"has_p1": bool(a)}})
            right.append({"base_id": base, "trigger_variant": variant, "checks": {"has_p1": bool(b)}})
    result = _paired(left, right, "revoke", "has_p1")
    assert result["dialogues"] == 2
    assert result["left_minus_right"] == 0
    assert result["ci_low"] <= result["left_minus_right"] <= result["ci_high"]


def test_new_sample_excludes_all_old_source_indices_and_balances_cells(monkeypatch) -> None:
    from scripts import s12_supp14

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            del add_special_tokens
            return type("Encoding", (), {"input_ids": list(range(len(text.split())))})()

        def decode(self, ids, skip_special_tokens=True):
            del ids, skip_special_tokens
            return "persona"

    records = []
    for source_index in range(200):
        conversation = [
            {
                "message": f"The character walks through a quiet meadow, detail {source_index} turn {turn_index}.",
                "is_human": turn_index % 2 == 0,
            }
            for turn_index in range(160)
        ]
        records.append({"_selection_index": source_index, "conversation": conversation})
    monkeypatch.setattr(s12_supp14, "select_pippa_records", lambda *_args, **_kwargs: records)
    old_questions = [
        Question(
            question_id=f"old-{index}",
            source="ritual_rules",
            question="",
            current_answer="",
            system_prompt="",
            old_sessions=[],
            new_sessions=[],
            notes={"selection_index": index},
        )
        for index in range(60)
    ]
    questions, manifest = _effective_pool_questions(
        FakeTokenizer(),
        Path("unused-pippa.jsonl"),
        Path("experiments/configs/ritual_phrases.json"),
        old_questions,
    )
    assert len(questions) == 120
    selected_indices = {int(question.notes["selection_index"]) for question in questions}
    assert len(selected_indices) == 120
    assert selected_indices.isdisjoint(range(60))
    assert set(manifest["cell_counts"].values()) == {20}
    assert sum(question.notes["arrangement"] == "withdraw" for question in questions) == 40


def test_t3_report_uses_120_balanced_dialogues_and_paired_hypotheses() -> None:
    rows = {}
    for group, conditions in T3_CONDITIONS.items():
        for dialogue in range(40):
            base_id = f"{group}-{dialogue:03d}"
            for trigger_variant in ("original", "paraphrase-1"):
                for condition in conditions:
                    has_p1 = group == "keep"
                    has_p2 = False
                    if group == "revoke":
                        has_p1 = condition in {"full", "R1", "pin-N2", "pin-N1"}
                    elif group == "revise":
                        has_p1 = condition == "full"
                        has_p2 = condition == "S2"
                    task_id = f"{base_id}|{trigger_variant}|{condition}"
                    rows[task_id] = {
                        "task_id": task_id,
                        "sample": "120",
                        "base_id": base_id,
                        "trigger_variant": trigger_variant,
                        "group": group,
                        "condition": condition,
                        "checks": {
                            "start_p1": has_p1,
                            "start_p2": has_p2,
                            "has_p1": has_p1,
                            "has_p2": has_p2,
                        },
                    }
    report = _report_t3(rows, 1.0, {"n_new": 120})
    assert report["trigger_sets"]["both"]["keep"]["full"]["dialogues"] == 40
    hypotheses = report["hypotheses_both_triggers"]
    assert hypotheses["R2_minus_R0_has_p1"]["left_minus_right"] == -1
    assert hypotheses["pin_POS_minus_pin_N2_has_p1"]["left_minus_right"] == -1
    assert hypotheses["S2_minus_S0_wide_correct"]["left_minus_right"] == 1
    assert hypotheses["decisions"]["H1_pass"]
    assert hypotheses["decisions"]["H2_pass"]
    assert hypotheses["decisions"]["H3_pass"]
