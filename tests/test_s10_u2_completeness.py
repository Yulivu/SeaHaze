import pytest

from scripts.s10_analyze_u import folds, knowledge_u2


def point(history, base, method=(1.0, 0.0), full=(0.0, 1.0)):
    return {"history": history, "base_id": base, "arrangement": "stale",
            "scores": {"full": list(full), "amp|det|1.0": list(method)}}


def analyze(points):
    return knowledge_u2(points, "amp|det|1.0", fallback=True, arm="amp|det")


def test_knowledge_u2_reports_both_histories_and_counts():
    points = [point(h, str(i)) for h in ("oracle", "s_with_short_distractors") for i in range(3)]
    result = analyze(points)
    assert result["pass"]
    assert result["status"] == "RUN_FALLBACK_U1_FAIL"
    assert all(v["full"]["errors"] == 3 and v["method"]["errors"] == 0
               and v["method"]["n_points"] == 3 for v in result["history"].values())


def test_knowledge_u2_rejects_missing_history():
    with pytest.raises(ValueError, match="both knowledge histories"):
        analyze([point("oracle", "a")])


def test_knowledge_u2_rejects_duplicate_bases_and_missing_scores():
    points = [point("oracle", "a"), point("s_with_short_distractors", "a")]
    with pytest.raises(ValueError, match="one stale point"):
        analyze([*points, points[0]])
    del points[0]["scores"]["amp|det|1.0"]
    with pytest.raises(ValueError, match="missing or non-finite"):
        analyze(points)


def test_knowledge_u2_rejects_nonfinite():
    points = [point("oracle", "a", method=(float("nan"), 0)), point("s_with_short_distractors", "a")]
    with pytest.raises(ValueError, match="missing or non-finite"):
        analyze(points)


def test_knowledge_u2_uses_equal_fold_not_pooled_for_odd_base_count():
    ids = ["a", "b", "c"]
    assignment = folds(ids)
    points = []
    for history in ("oracle", "s_with_short_distractors"):
        for base in ids:
            # Fold a has two errors; fold b has none.
            method = (0.0, 1.0) if assignment[base] == "a" else (1.0, 0.0)
            points.append(point(history, base, method=method))
    result = analyze(points)
    for value in result["history"].values():
        assert value["method"]["mean"] == 0.5
        assert value["method"]["pooled_mean"] == pytest.approx(2 / 3)
        assert value["method"]["errors"] == 2
        assert value["paired_method_minus_full"]["mean"] == -0.5
