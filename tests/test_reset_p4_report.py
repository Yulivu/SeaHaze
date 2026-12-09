from __future__ import annotations

from scripts.reset_p4_report import CONDITIONS, _complete_prefix, _markdown


def test_complete_prefix_stops_at_first_incomplete_item() -> None:
    items = [{"item_id": f"i{index}"} for index in range(3)]
    responses = []
    for item_id in ("i0", "i1"):
        responses.extend({"item_id": item_id, "condition": condition} for condition in CONDITIONS)
    responses.extend({"item_id": "i2", "condition": condition} for condition in CONDITIONS[:-1])
    assert [item["item_id"] for item in _complete_prefix(items, responses, CONDITIONS)] == ["i0", "i1"]


def test_markdown_handles_metrics_absent_from_operation_subset() -> None:
    conditions = {
        "none": {
            "n": 1,
            "target_score": 1.0,
            "lva": None,
            "recurrence_rate": None,
            "keep_rate": 1.0,
            "false_revoke_rate": None,
            "invalid_rate": 0.0,
        }
    }
    report = {
        "complete_prefix_n": 1,
        "total_items": 1,
        "condition_counts": {"none": 1},
        "tables": {
            name: {"conditions": conditions}
            for name in ("all", "clue", "universal", "measurable_v2", "r1", "r_ge_4")
        },
    }
    text = _markdown(report)
    assert "| none | 1 | 1.0000 | NA | NA | 1.0000 | NA | NA | NA | 0.0000 |" in text
