from scripts.reset_p3_b4_gemma_stage_b import _select_pairs


def test_select_pairs_uses_best_update_per_setting_above_threshold():
    scores = {
        ("h", 1, 3): {"history_id": "h", "setting_index": 1, "update_index": 3, "score": -1.0},
        ("h", 1, 5): {"history_id": "h", "setting_index": 1, "update_index": 5, "score": 2.0},
        ("h", 2, 5): {"history_id": "h", "setting_index": 2, "update_index": 5, "score": -3.0},
    }

    assert _select_pairs(scores, "h", -2.0) == {(1, 5)}
