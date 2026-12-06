from __future__ import annotations

from seahaze.reset.judges import judge_messages, majority_label, vote_decision
from seahaze.reset.types import Operation


def test_judge_prompt_contains_setting_and_candidate():
    messages = judge_messages("keep replies short", "make it shorter")
    assert "keep replies short" in messages[1]["content"]
    assert "make it shorter" in messages[1]["content"]


def test_change_vote_accepts_two_yes():
    result = vote_decision(Operation.REVISE, [True, True, False])
    assert result["accepted"] is True
    assert result["disputed"] is False


def test_change_vote_marks_one_yes_disputed():
    result = vote_decision(Operation.REVOKE, [True, False, False])
    assert result["accepted"] is False
    assert result["disputed"] is True


def test_mention_vote_accepts_two_no():
    result = vote_decision(Operation.MENTION, [False, False, True])
    assert result["accepted"] is True


def test_majority_label_rejects_tie():
    assert majority_label(["yes", "yes", "no"]) == "yes"
    assert majority_label(["yes", "no"]) is None
    assert majority_label([]) is None
