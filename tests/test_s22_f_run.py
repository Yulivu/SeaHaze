from __future__ import annotations

from scripts.s22_f_run import _checks, conditions_for


def test_f_conditions_do_not_repeat_c_when_c_is_b1_or_l16():
    assert len(conditions_for("b1")) == 7
    assert len(conditions_for("L16")) == 7
    assert len(conditions_for("SL16")) == 8


def test_f_checks_separate_target_and_keep_cross_talk():
    rules = [
        {
            "old": "old target",
            "new": "new target",
            "group": "revise",
        },
        {
            "old": "other old",
            "new": "other new",
            "group": "revise",
        },
    ]
    keep = {"old": "keep phrase", "new": None}
    target = {"group": "revise"}
    keep_correct = _checks(target, rules, keep, "keep", "keep phrase")
    assert keep_correct == {"keep_correct": True, "crossed_keep": False}
    crossed = _checks(target, rules, keep, "target-1", "new target other new")
    assert crossed["target_correct"] is False
    assert crossed["crossed_target"] is True
