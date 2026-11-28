from __future__ import annotations

from scripts import s20_lookback_common as common


def _score_table(hits: dict[tuple[str, int], int]) -> dict:
    table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        table[group] = {}
        for score in ("sum", "mean"):
            table[group][score] = {}
            for k in (1, 2, 3):
                table[group][score][f"rule_top{k}"] = {
                    "k": hits.get((score, k), 0),
                    "n": 40,
                }

    return table


def test_choose_score_setting_prefers_small_k_then_sum():
    table = _score_table({("mean", 1): 40, ("sum", 1): 40, ("sum", 2): 40})

    setting = common.choose_score_setting(table)

    assert setting["score_star"] == "sum"
    assert setting["k_star"] == 1
    assert setting["meets_0_95"]


def test_choose_judge_setting_uses_recall_after_false_positive_caps():
    table = {
        "J1": {
            "mention_changed": {"k": 1, "n": 80},
            "keep_false_segments": {"k": 1, "n": 80},
            "hardneg_false_segments": {"k": 1, "n": 80},
            "revoke_recall": {"k": 60, "n": 76},
            "revise_recall": {"k": 40, "n": 58},
        },
        "J2": {
            "mention_changed": {"k": 1, "n": 80},
            "keep_false_segments": {"k": 1, "n": 80},
            "hardneg_false_segments": {"k": 1, "n": 80},
            "revoke_recall": {"k": 70, "n": 76},
            "revise_recall": {"k": 50, "n": 58},
        },
        "J3": {
            "mention_changed": {"k": 9, "n": 80},
            "keep_false_segments": {"k": 0, "n": 80},
            "hardneg_false_segments": {"k": 0, "n": 80},
            "revoke_recall": {"k": 76, "n": 76},
            "revise_recall": {"k": 58, "n": 58},
        },
    }

    setting = common.choose_judge_setting(table)

    assert setting["judge_star"] == "J2"
    assert setting["eligible"] == ["J1", "J2"]


def test_prompt_decision_orients_yes_no_by_judge():
    assert common.prompt_decision("J1", "yes")
    assert common.prompt_decision("J2", "yes")
    assert common.prompt_decision("J3", "no")
    assert not common.prompt_decision("J3", "yes")


def test_scored_spans_breaks_ties_by_message_index():
    row = {
        "user_spans": [
            {"message_index": 7, "mass": 3.0, "mean": 1.5},
            {"message_index": 2, "mass": 3.0, "mean": 1.0},
        ]
    }

    assert [value["message_index"] for value in common.scored_spans(row, "sum")] == [2, 7]


def test_deduplicate_spans_preserves_first_occurrence():
    assert common.deduplicate_spans([(2, 4), (1, 3), (2, 4)]) == [(2, 4), (1, 3)]
