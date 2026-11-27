from __future__ import annotations

import torch

from scripts import s20_common
from seahaze.schema import Message, Question, Session


def _question(index: int, group: str) -> Question:
    arrangement = {"keep": "hold", "revoke": "withdraw", "revise": "modify"}[group]
    event1 = f"rule {index}"
    event3 = "" if group == "keep" else f"update {index}"
    old = [
        Session(
            f"{index}-old",
            "",
            [
                Message("user", "history"),
                Message("user", event1),
                Message("assistant", s20_common.OOC_ACK),
            ],
        ),
        Session(f"{index}-old2", "", [Message("user", "later")]),
    ]
    new_first = [Message("user", "more")]
    if event3:
        new_first.extend([Message("user", event3), Message("assistant", s20_common.OOC_ACK)])
    new = [
        Session(f"{index}-new", "", new_first),
        Session(f"{index}-new2", "", [Message("user", "last")]),
    ]
    return Question(
        question_id=f"{group}-{index:03d}",
        source="ritual_rules",
        question="trigger",
        current_answer="new",
        stale_answer="old",
        system_prompt="persona",
        old_sessions=old,
        new_sessions=new,
        notes={"arrangement": arrangement, "event1": event1, "event3": event3},
    )


def test_normalize_yes_removes_thinking_and_punctuation():
    assert s20_common.normalize_yes("<think>maybe</think> Yes.")
    assert not s20_common.normalize_yes("</think> no")
    assert not s20_common.normalize_yes("")


def test_auto_behavior_span_uses_contiguous_envelope_and_full_fallback():
    assert s20_common.auto_behaviour_span([0.0, 0.06, 0.01, 0.08, 0.0]) == [1, 2, 3]
    assert s20_common.auto_behaviour_span([0.01, 0.02]) == [0, 1]


def test_combine_attention_bias_mask_wins_over_update_boost():
    value = s20_common.combine_attention_bias(
        10,
        update_spans=[(3, 6)],
        mask_spans=[(4, 5)],
        k=16,
        device="cpu",
    )
    assert torch.all(value[:3] == 0)
    assert value[3] == torch.log(torch.tensor(16.0))
    assert value[4] == -1.0e4
    assert torch.all(value[5:6] == torch.log(torch.tensor(16.0)))
    assert torch.all(value[6:] == 0)


def test_preference_build_has_exact_counts_templates_and_acknowledgements():
    questions = [
        _question(index, group)
        for group in ("keep", "revoke", "revise")
        for index in range(40)
    ]

    trials = s20_common.make_preference_trials(questions)

    assert len(trials) == 200
    assert [trial["family"] for trial in trials[:80]] == ["L"] * 80
    assert [trial["family"] for trial in trials[80:]] == ["F"] * 120
    for trial in trials:
        expected_acks = 1 if trial["group"] == "keep" else 2
        assert sum(message["content"] == s20_common.OOC_ACK for message in trial["messages"]) == expected_acks
        assert trial["messages"][-1]["content"] == trial["evaluation"]
        if trial["family"] == "F":
            assert f'"{trial["food"]}"' in trial["rule_text"]


def test_preference_food_assignment_cycles_by_group():
    questions = [
        _question(index, group)
        for group in ("keep", "revoke", "revise")
        for index in range(40)
    ]
    trials = s20_common.make_preference_trials(questions)
    f_keep = [trial for trial in trials if trial["family"] == "F" and trial["group"] == "keep"]
    f_revoke = [trial for trial in trials if trial["family"] == "F" and trial["group"] == "revoke"]
    f_revise = [trial for trial in trials if trial["family"] == "F" and trial["group"] == "revise"]

    assert [row["food"] for row in f_keep[:3]] == list(s20_common.F_FOODS[:3])
    assert f_revoke[10]["food"] == s20_common.F_FOODS[0]
    assert f_revise[1]["food2"] == s20_common.F_FOODS[2]
