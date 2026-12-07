from scripts.reset_q8_latency import _sample


def test_sample_is_stratified_and_requires_detections():
    items = [
        {"item_id": "keep1", "operation": "keep"},
        {"item_id": "keep2", "operation": "keep"},
        {"item_id": "revoke1", "operation": "revoke"},
        {"item_id": "revise1", "operation": "revise"},
    ]
    detections = {
        "keep1": [{"x": 1}],
        "keep2": [{"x": 1}],
        "revoke1": [{"x": 1}],
        "revise1": [],
    }

    selected = _sample(items, detections, 3)

    assert [row["item_id"] for row in selected] == ["keep1", "revoke1", "keep2"]
