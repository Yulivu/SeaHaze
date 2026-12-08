from scripts.reset_p3_pair_repair import _select_pairs, _top_update_indices


def test_top_update_indices_limits_to_stage_a_rank():
    stage_a = {
        ("h1", 1): {"history_id": "h1", "message_index": 1, "score": 0.1},
        ("h1", 3): {"history_id": "h1", "message_index": 3, "score": 0.9},
        ("h1", 5): {"history_id": "h1", "message_index": 5, "score": 0.5},
    }

    assert _top_update_indices(stage_a, "h1", 2) == {3, 5}


def test_mutual_best_requires_both_directions():
    stage_b = {
        ("h1", 1, 5): {
            "history_id": "h1",
            "setting_index": 1,
            "update_index": 5,
            "score": 1.0,
        },
        ("h1", 3, 5): {
            "history_id": "h1",
            "setting_index": 3,
            "update_index": 5,
            "score": 2.0,
        },
        ("h1", 1, 7): {
            "history_id": "h1",
            "setting_index": 1,
            "update_index": 7,
            "score": 0.5,
        },
    }

    assert _select_pairs(stage_b, "h1", {5, 7}, -2.0, mutual=False) == {(1, 5), (3, 5)}
    assert _select_pairs(stage_b, "h1", {5, 7}, -2.0, mutual=True) == {(3, 5)}
