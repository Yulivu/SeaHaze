from scripts.reset_p3_b3_rank_diagnostics import (
    _detected_pairs,
    _rank_bins,
    _recall_by_ambiguity,
)


def _item(item_id, ambiguity, operation="revise", twin_of=None):
    return {
        "item_id": item_id,
        "ambiguity": ambiguity,
        "operation": operation,
        "twin_of": twin_of,
        "event_positions": [
            {"setting_message_index": 1, "update_message_index": 3},
        ],
    }


def test_rank_bins_reports_combined_thresholds():
    report = _rank_bins([1, 3, None, 30])

    assert report["n"] == 4
    assert report["top4"] == 2
    assert report["not_found"] == 1
    assert report["untop24"] == 1


def test_recall_by_ambiguity_separates_twins():
    items = [
        _item("a", "L0", twin_of="base"),
        _item("b", "L1"),
    ]
    detected = {"a": {(1, 3)}, "b": {(0, 3)}}

    report = _recall_by_ambiguity(items, detected)

    assert report["L0"]["exact_pair_recall"] == 1
    assert report["L1"]["exact_pair_recall"] == 0
    assert report["L1"]["update_only_pair_recall"] == 1
    assert report["L0_twins"]["items"] == 1


def test_detected_pairs_accepts_pair_detector_schema():
    assert _detected_pairs({"pairs_private": [[1, 3]]}) == {(1, 3)}
