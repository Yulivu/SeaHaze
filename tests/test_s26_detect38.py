from __future__ import annotations

from scripts.s26_detect38 import _profile_summary, _rank


def _profile(values):
    return {
        "user_spans": [
            {
                "message_index": index,
                "primary_sum": primary,
                "all_sum": all_value,
            }
            for index, (primary, all_value) in enumerate(values)
        ]
    }


def test_rank_filters_to_earlier_messages_and_breaks_ties_by_index():
    profile = _profile([(2.0, 1.0), (2.0, 3.0), (10.0, 10.0)])
    assert [row["message_index"] for row in _rank(profile, "primary", 2)] == [0, 1]
    assert [row["message_index"] for row in _rank(profile, "all", 3)] == [2, 1, 0]


def test_headset_selection_prefers_more_rule_top2_items_and_ties_to_all():
    items = [
        {"item_id": "x", "rule_index": 0, "scan_indices": [3]},
        {"item_id": "y", "rule_index": 0, "scan_indices": [3]},
    ]
    profiles = {
        "x": _profile([(3.0, 1.0), (2.0, 2.0), (1.0, 3.0)]),
        "y": _profile([(1.0, 3.0), (3.0, 2.0), (2.0, 1.0)]),
    }
    selected, result = _profile_summary(items, profiles)
    assert selected == "all"
    assert result["primary"]["rule_top2_items"] == 1
    assert result["all"]["rule_top2_items"] == 1
