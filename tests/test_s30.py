from __future__ import annotations

import torch

from scripts import s30_detection, s30_final, s30_public


def test_index_spans_groups_contiguous_indices():
    assert s30_public._index_spans([4, 1, 2, 8, 9]) == [
        (1, 3),
        (4, 5),
        (8, 10),
    ]


def test_cicm_setting_parsers():
    assert s30_final._parse_cicm_original("cicm-k128-m8") == (128, 8)
    assert s30_final._parse_cicm_extended("cicm-ext-all-m4") == 4
    assert s30_public._parse_setting("cicm-k64-m2") == (64, 2)


def test_public_cicm_bias_only_uses_selected_heads():
    store = {
        0: {
            "p0": {
                "current": torch.full((24,), 2.0),
                "old": torch.zeros(24),
                "current_indices": [1],
                "old_indices": [2],
            }
        }
    }
    bias = s30_public._public_cicm_bias(
        store,
        [{"layer": 0, "head": 3}],
        multiplier=4,
        full_layers=[0],
        key_len=4,
        device="cpu",
    )
    assert bias[0][3, 1].item() > 0
    assert bias[0][3, 2].item() < 0
    assert torch.count_nonzero(bias[0][torch.arange(24) != 3]) == 0


def test_detection_metrics_uses_exact_true_pair():
    items = [
        {
            "item_id": "r",
            "group": "revoke",
            "rule_index": 2,
            "annotated_update_index": 5,
        },
        {
            "item_id": "k",
            "group": "keep",
            "rule_index": 1,
        },
        {
            "item_id": "h",
            "group": "hardneg",
            "rule_index": 1,
        },
    ]
    pairs = {
        "r": [(2, 5)],
        "k": [(1, 4)],
        "h": [],
    }
    metrics = s30_detection._detection_metrics(items, pairs)
    assert metrics["AU1R"]["k"] == 1
    assert metrics["AU2R"]["keep"] == 1
    assert metrics["AU2R"]["hardneg"] == 0
