from scripts.s10_analyze_u import detection_metrics, fallback_comparison_groups


def test_detector_old_metrics_include_missed_updates_and_false_alarms():
    result = detection_metrics({
        "found": {"ideal_upd": [[2, 1]], "det_upd": [[2, 1]],
                  "ideal_old": [[0, 1]], "det_old": [[0, 1]]},
        "missed": {"ideal_upd": [[2, 1]], "det_upd": [], "ideal_old": [[0, 1]], "det_old": []},
        "false": {"ideal_upd": [], "det_upd": [[1, 2]], "ideal_old": [], "det_old": [[0, 2]]},
    })
    assert result["step2"]["tp"] == 1
    assert result["step2"]["predicted"] == result["step2"]["truth"] == 2
    assert result["step2"]["precision"] == result["step2"]["recall"] == 0.5
    assert "union" in result["step2"]["scope"]


def test_fallback_comparison_uses_fixed_beta_one():
    points = [
        {"base_id": "a", "arrangement": "modify", "scores": {
            "amp|det|1.0": [0, 1], "amp|det|8.0": [1, 0]}},
        {"base_id": "b", "arrangement": "withdraw", "scores": {
            "amp|det|1.0": [0, 1], "amp|det|8.0": [1, 0]}},
    ]
    assert fallback_comparison_groups(points) == {"a": [1], "b": [1]}
