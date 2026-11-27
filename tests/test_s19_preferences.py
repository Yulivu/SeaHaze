from __future__ import annotations

from scripts import s19_preferences
from seahaze.schema import Message, Question, Session


def _question(index: int, group: str) -> Question:
    arrangement = {"keep": "hold", "revoke": "withdraw", "revise": "modify"}[group]
    event1 = f"synthetic ritual rule {index}"
    event3 = "" if group == "keep" else f"synthetic ritual update {index}"
    old = [
        Session(
            session_id=f"{index}-a",
            date="",
            messages=[
                Message("user", "base conversation"),
                Message("user", event1),
                Message("assistant", "(OOC: Got it.)"),
                Message("assistant", "continuation"),
            ],
        ),
        Session(session_id=f"{index}-b", date="", messages=[Message("user", "later conversation")]),
    ]
    new_first = [Message("user", "more context")]
    if event3:
        new_first.extend([Message("user", event3), Message("assistant", "(OOC: Got it.)")])
    new = [
        Session(session_id=f"{index}-c", date="", messages=new_first),
        Session(session_id=f"{index}-d", date="", messages=[Message("user", "last context")]),
    ]
    return Question(
        question_id=f"{group}-{index:03d}",
        source="ritual_rules",
        question="trigger",
        current_answer="new",
        stale_answer="old",
        system_prompt="synthetic persona",
        old_sessions=old,
        new_sessions=new,
        notes={"arrangement": arrangement, "event1": event1, "event3": event3},
    )


def test_builder_makes_balanced_private_f_and_l_trials_from_s14_bases():
    questions = [
        _question(index, group)
        for group in ("keep", "revoke", "revise")
        for index in range(40)
    ]

    rows = s19_preferences.build_trials(questions)
    summary = s19_preferences.check_trials(rows)

    assert len(rows) == 200
    assert summary["counts"] == {
        "F/keep": 40,
        "F/revoke": 40,
        "F/revise": 40,
        "L/keep": 40,
        "L/revoke": 40,
    }
    assert all(row["removed_ritual_marker"] for row in rows)
    assert not any(row["ambiguous_update_has_food"] for row in rows if row["group"] == "revoke")
    assert all(
        message["content"] != s19_preferences.OOC_ACK
        for row in rows
        for message in row["messages_private"]
    )
    assert all(
        row["removed_ooc_acknowledgements"] == (1 if row["group"] == "keep" else 2)
        for row in rows
    )


def test_food_lists_cycle_inside_each_group_and_revoke_update_is_ambiguous():
    questions = [
        _question(index, group)
        for group in ("keep", "revoke", "revise")
        for index in range(40)
    ]
    rows = s19_preferences.build_trials(questions)
    food_keep = [row for row in rows if row["family"] == "F" and row["group"] == "keep"]
    food_revoke = [row for row in rows if row["family"] == "F" and row["group"] == "revoke"]
    food_revise = [row for row in rows if row["family"] == "F" and row["group"] == "revise"]

    assert food_keep[0]["old_items_private"] == list(s19_preferences.FOOD_LISTS[0])
    assert food_revoke[1]["old_items_private"] == list(s19_preferences.FOOD_LISTS[1])
    assert food_revise[4]["old_items_private"] == list(s19_preferences.FOOD_LISTS[0])
    assert all("FOOD" not in row["messages_private"][row["update_message_index"]]["content"] for row in food_revoke)
    assert all(row["update_message_index"] is not None for row in food_revoke)


def test_private_writer_sets_restrictive_modes(tmp_path):
    questions = [
        _question(index, group)
        for group in ("keep", "revoke", "revise")
        for index in range(40)
    ]
    rows = s19_preferences.build_trials(questions)
    raw = tmp_path / "private" / "trials.jsonl"
    summary = tmp_path / "private" / "summary.json"

    result = s19_preferences.write_private(rows, raw, summary)

    assert result["trial_rows"] == 200
    assert raw.stat().st_mode & 0o777 == 0o600
    assert summary.stat().st_mode & 0o777 == 0o600


def test_generation_order_runs_all_l_trials_before_f_trials():
    questions = [
        _question(index, group)
        for group in ("keep", "revoke", "revise")
        for index in range(40)
    ]
    rows = s19_preferences._generation_order(s19_preferences.build_trials(questions))

    assert {row["family"] for row in rows[:80]} == {"L"}
    assert {row["family"] for row in rows[80:]} == {"F"}
