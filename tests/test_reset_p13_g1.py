import copy

import pytest

from scripts.reset_p13_backend import CONDITIONS
from seahaze.reset.p13_g1 import evaluate_g1


def rows():
    result = []
    scores = {name: 40 for name in CONDITIONS}
    scores.update({"SA-1": 50, "SA-2": 51, "SA-3": 49, "SpotLight-0.3": 48})
    for index in range(100):
        for name in CONDITIONS:
            result.append({"item_id": str(index), "base_id": str(index // 2), "condition": name,
                           "operation": "revoke", "length": "full_256", "valid": True,
                           "gated_correct": index < scores[name], "repeat_degenerate": False,
                           "qwen_yes": True, "gemma_yes": True})
    return result


def test_g1_paired_bootstrap_and_strict_two_point_tie():
    result = evaluate_g1(rows(), CONDITIONS, expected_items=100, draws=300)
    assert result["spotlight_representative"] == "SpotLight-0.3"
    assert result["variants"]["SA-1"]["paired_vs_v4"]["ci_low"] > 0
    assert result["variants"]["SA-3"]["pass"]
    assert result["winner"] == "SA-2"  # SA-3 is exactly two points below the best.


def test_g1_fails_closed_on_missing_duplicate_or_unparseable_vote():
    complete = rows()
    with pytest.raises(ValueError, match="coverage"):
        evaluate_g1(complete[:-1], CONDITIONS, expected_items=100)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_g1(complete + [copy.deepcopy(complete[0])], CONDITIONS, expected_items=100)
    complete[0]["gemma_yes"] = None
    with pytest.raises(ValueError, match="unjudged"):
        evaluate_g1(complete, CONDITIONS, expected_items=100)


def test_g1_rejects_invalid_and_repetition_regressions_separately():
    complete = rows()
    for row in complete:
        if row["condition"] == "SA-1" and int(row["item_id"]) >= 98:
            row.update(valid=False, gated_correct=False, repeat_degenerate=True)
    result = evaluate_g1(complete, CONDITIONS, expected_items=100, draws=100)
    assert not result["variants"]["SA-1"]["gates"]["invalid_at_most_v4_plus_1_point"]
    assert not result["variants"]["SA-1"]["gates"]["repeat_at_most_v4_plus_1_point"]


def test_spotlight_tie_never_guesses_representative():
    complete = rows()
    for row in complete:
        if row["condition"] == "SpotLight-0.4":
            row["gated_correct"] = int(row["item_id"]) < 48
    result = evaluate_g1(complete, CONDITIONS, expected_items=100, draws=100)
    assert result["spotlight_best_conditions"] == ["SpotLight-0.3", "SpotLight-0.4"]
    assert result["spotlight_representative"] is None
    assert result["variants"]["SA-3"]["gates"]["not_below_spotlight"]
