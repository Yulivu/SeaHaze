from scripts.reset_p8_latency import _quartiles, _select


def test_latency_quartiles() -> None:
    assert _quartiles([])["n"] == 0
    result = _quartiles([1.0, 2.0, 3.0, 4.0, 5.0])
    assert result["median"] == 3.0
    assert result["q1"] == 2.0
    assert result["q3"] == 4.0


def test_latency_select_requires_detection_and_design_valid() -> None:
    items = [
        {"item_id": "a", "operation": "revoke", "reset_type": "T8"},
        {"item_id": "b", "operation": "revoke", "reset_type": "T7"},
        {"item_id": "c", "operation": "revise", "reset_type": "T3"},
    ]
    detections = {"a": [{"target_index": 1}], "b": [{"target_index": 1}]}
    assert [row["item_id"] for row in _select(items, detections, 2)] == ["a"]
