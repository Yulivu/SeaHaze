from scripts.reset_p2_metrics import _metric
from seahaze.reset.p7_reporting import _point, metric_intervals


def make_row(base, reset_type, operation, correct, *, valid=True, old=False, cross=False):
    return {
        "base_id": base, "reset_type": reset_type, "operation": operation,
        "gated_correct": correct and valid, "raw_correct": correct,
        "valid": valid, "old_match": old, "cross_use": cross,
    }


def test_points_match_p2_and_bootstrap_by_dialogue():
    rows = [
        make_row("a", "T1", "revoke", False, old=True),
        make_row("a", "T1", "keep", True),
        make_row("b", "T3", "mention", True, old=True),
        make_row("c", "T8", "revise", True, cross=True),
    ]
    p2 = _metric(rows)
    point = _point(rows)
    assert all(point[key] == p2[key] for key in point)
    result = metric_intervals(rows, draws=50, seed=1)
    assert result["base_dialogues"] == 3 and result["n"] == 4
    assert result["intervals"]["target_score"]["valid_draws"] == 50
    assert result == metric_intervals(rows, draws=50, seed=1)


def test_invalid_excluded_by_default_even_for_bootstrap():
    rows = [make_row("a", "T1", "keep", True), make_row("b", "T6", "revise", False)]
    assert metric_intervals(rows, draws=10)["n"] == 1
    assert metric_intervals(rows, draws=10, include_invalid=True)["n"] == 2
    assert metric_intervals([rows[1]], draws=10) == {}
