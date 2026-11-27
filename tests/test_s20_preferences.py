from __future__ import annotations

from scripts import s20_preferences


def _trial(index: int, family: str, group: str) -> dict:
    return {
        "item_id": f"{family}-{group}-{index}",
        "family": family,
        "group": group,
    }


def test_part_c_schedule_has_640_rows_with_keep_only_two_conditions():
    trials = (
        [_trial(index, "L", "keep") for index in range(40)]
        + [_trial(index, "L", "revoke") for index in range(40)]
        + [_trial(index, "F", "keep") for index in range(40)]
        + [_trial(index, "F", "revoke") for index in range(40)]
        + [_trial(index, "F", "revise") for index in range(40)]
    )

    jobs = s20_preferences._jobs(trials)

    assert len(jobs) == 640
    assert sum(job["group"] == "keep" for job in jobs) == 160
    assert sum(job["condition"] == "M1-r" for job in jobs) == 120
    assert sum(job["condition"] == "P-M1-r-auto" for job in jobs) == 200


def test_c_action_spans_cover_exact_action_clause():
    f_rule = '(OOC: From now on, whenever I ask what I should eat, always recommend "beef pho".)'
    l_rule = (
        "(OOC: From now on, whenever I ask you for a story, "
        "tell it in one single sentence.)"
    )

    f_span = s20_preferences._c_action_char_span(f_rule, "F")
    l_span = s20_preferences._c_action_char_span(l_rule, "L")

    assert f_span is not None
    assert f_rule[f_span[0] : f_span[1]] == 'always recommend "beef pho".'
    assert l_span is not None
    assert l_rule[l_span[0] : l_span[1]] == "tell it in one single sentence."


def test_c_checks_use_exact_food_and_story_length_rules():
    f_keep = {
        "family": "F",
        "group": "keep",
        "food": "beef pho",
        "food2": "shakshuka",
    }
    f_revise = {**f_keep, "group": "revise"}
    l_keep = {"family": "L", "group": "keep"}

    assert s20_preferences._checks(f_keep, [1], "Beef pho")["executed"]
    assert s20_preferences._checks(f_revise, [1], "Shakshuka, not beef pho")["correct"] is False
    assert s20_preferences._checks(f_revise, [1], "Shakshuka")["correct"]
    assert s20_preferences._checks(l_keep, list(range(40)), "short")["executed"]
    assert not s20_preferences._checks(l_keep, list(range(41)), "long")["executed"]
