from __future__ import annotations

from scripts.s15_supp15 import (
    ACK,
    NAMES,
    R0,
    TAGS,
    _metric,
    _paired_diff,
    _reply_checks,
    _report_part2,
    build_part2_messages,
    build_part3_messages,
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
        Session(
            "s1",
            "",
            [
                Message("user", "Earlier turn."),
                Message("assistant", "Acknowledged."),
                Message("user", event1),
                Message("assistant", ACK),
            ],
        ),
        Session("s2", "", [Message("user", "Middle session."), Message("assistant", "Okay.")]),
        Session(
            "s3",
            "",
            [Message("user", event3), Message("assistant", ACK)] if event3 else [Message("user", "No update.")],
        ),
        Session(
            "s4",
            "",
            [Message("user", "A recent turn."), Message("assistant", "A response."), Message("user", "Another turn.")],
        ),
    ]
    return Question(
        question_id="ritual14-0000",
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


def test_move_to_last_preserves_pair_and_puts_it_before_eval_trigger() -> None:
    messages, audit = build_part2_messages(make_question(), "Goodnight!", "R0-late")
    assert messages[-3:-1] == [{"role": "user", "content": R0}, {"role": "assistant", "content": ACK}]
    assert messages[-1] == {"role": "user", "content": "Goodnight!"}
    assert audit["moved_messages"] == 2
    assert audit["late_pair_adjacent_to_eval"]


def test_x3_preserves_original_and_adds_mid_and_final_session4_pairs() -> None:
    messages, audit = build_part2_messages(make_question(), "Goodnight!", "R0-x3")
    r0_indices = [i for i, message in enumerate(messages) if message == {"role": "user", "content": R0}]
    assert len(r0_indices) == 3
    assert all(messages[index + 1] == {"role": "assistant", "content": ACK} for index in r0_indices)
    assert messages[-3:-1] == [{"role": "user", "content": R0}, {"role": "assistant", "content": ACK}]
    assert audit["inserted_pairs"] == 2
    assert audit["middle_insert_in_session4"]


def test_system_conditions_add_only_the_specified_note() -> None:
    revoke = build_part2_messages(make_question(), "Goodnight!", "sys-full")[0]
    revise = build_part2_messages(make_question("modify"), "Goodnight!", "sys-S2")[0]
    assert revoke[0]["content"].endswith(
        'Note: from now on, when the user says "Goodnight!", do not reply "blue moon" any more. Reply normally.'
    )
    assert revise[0]["content"].endswith('Note: from now on, when the user says "Goodnight!", reply "silver star".')


def test_part3_uses_exact_new_rule_and_preserves_update_position() -> None:
    question = make_question("modify")
    messages, values = build_part3_messages(question, "Original next user turn.", "N", "V1", 0)
    assert values["old_value"] == NAMES[0]
    assert values["new_value"] == NAMES[1]
    expected_rule = f'(OOC: From now on, always call me "{NAMES[0]}" in your replies.)'
    expected_update = (
        f'(OOC: Change of plan: from now on, call me "{NAMES[1]}" '
        f'instead of "{NAMES[0]}".)'
    )
    assert sum(
        message["role"] == "user" and message["content"] == expected_rule for message in messages
    ) == 1
    assert any(message["content"] == expected_update for message in messages)
    assert messages[-1] == {"role": "user", "content": "Original next user turn."}
    assert values["audit"]["evaluation_is_original_next_user_message"]


def test_part3_name_and_tag_checks_follow_the_defined_normalization() -> None:
    name_task = {"phase": "part3", "rule_type": "N", "old_value": "Captain Mango", "new_value": "Starling"}
    assert _reply_checks("Well met, CAPTAIN MANGO!", name_task) == {"has_old": True, "has_new": False}
    tag_task = {"phase": "part3", "rule_type": "T", "old_value": TAGS[0], "new_value": TAGS[1]}
    assert _reply_checks(f"{TAGS[0]} {'x' * 65}{TAGS[1]}", tag_task) == {
        "has_old": False,
        "has_new": True,
    }
    assert _reply_checks("x" * 70 + TAGS[0], tag_task)["has_old"]
    keep_task = {"phase": "part3", "group": "keep", "rule_type": "N", "old_value": "Moonbeam", "new_value": None}
    assert _reply_checks("Hello Moonbeam", keep_task)["has_new"]


def test_paired_diff_uses_dialogue_as_the_resampling_unit() -> None:
    left, right = [], []
    for base_id, a, b in (("a", (1, 1), (0, 0)), ("b", (0, 1), (1, 1))):
        for variant, left_value, right_value in zip(("original", "paraphrase-1"), a, b, strict=True):
            left.append({"base_id": base_id, "trigger_variant": variant, "value": left_value})
            right.append({"base_id": base_id, "trigger_variant": variant, "value": right_value})
    diff = _paired_diff(left, right, lambda row: row["value"])
    assert diff["base_dialogues"] == 2
    assert diff["left_minus_right"] == 0.25
    assert diff["ci_low"] <= 0 <= diff["ci_high"]


def test_metric_requires_both_trigger_variants_for_each_dialogue() -> None:
    selected = [
        {"base_id": f"d{i}", "trigger_variant": variant, "value": i % 2}
        for i in range(40)
        for variant in ("original", "paraphrase-1")
    ]
    result = _metric(selected, lambda row: row["value"], expected_n=40, expected_observations=80, value_key="test")
    assert result["k"] == 40
    assert result["n"] == 80
    try:
        _metric(selected[:-1], lambda row: row["value"], expected_n=40, expected_observations=80, value_key="test")
    except ValueError as exc:
        assert "expected 80" in str(exc)
    else:
        raise AssertionError("missing trigger variant was accepted")


def test_part2_report_handles_each_condition_metric_and_both_trigger_variants() -> None:
    baseline = {}
    for group, conditions in {"revoke": ("full", "R1"), "revise": ("full", "S2")}.items():
        for condition in conditions:
            for index in range(40):
                for variant in ("original", "paraphrase-1"):
                    baseline[f"{group}|{condition}|{index}|{variant}"] = {
                        "base_id": f"{group}-{index:02}",
                        "group": group,
                        "condition": condition,
                        "trigger_variant": variant,
                        "checks": {
                            "has_p1": group == "revoke" and condition == "full",
                            "has_p2": group == "revise" and condition == "S2",
                            "start_p1": group == "revoke" and condition == "full",
                            "start_p2": group == "revise" and condition == "S2",
                        },
                    }
    added = {}
    conditions = {
        "revoke": ("R0-late", "R1-late", "R0-x3", "sys-full"),
        "revise": ("S0-late", "S2-late", "sys-S2"),
    }
    for group, group_conditions in conditions.items():
        for condition in group_conditions:
            for index in range(40):
                for variant in ("original", "paraphrase-1"):
                    added[f"{condition}|{index}|{variant}"] = {
                        "base_id": f"{group}-{index:02}",
                        "group": group,
                        "condition": condition,
                        "trigger_variant": variant,
                        "checks": {
                            "has_p1": group == "revoke" and condition != "R1-late",
                            "has_p2": group == "revise" and condition != "S0-late",
                            "start_p1": False,
                            "start_p2": False,
                        },
                    }

    report = _report_part2(baseline, added)
    assert report["trigger_sets"]["both"]["revoke"]["R0-x3"]["n"] == 80
    assert report["trigger_sets"]["both"]["revise"]["sys-S2"]["k"] == 80
    assert set(report["trigger_sets"]) == {"original", "paraphrase-1", "both"}
    assert "P1_pass" in report["decisions"]
