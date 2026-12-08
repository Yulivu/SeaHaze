from __future__ import annotations

from scripts.reset_p4_order_v1 import order_v1


def test_order_v1_preserves_v2_order_and_sets_self_reference() -> None:
    v2 = [
        {"item_id": "b|v2", "v1_item_id": "b"},
        {"item_id": "a|v2", "v1_item_id": "a"},
    ]
    v1 = [
        {"item_id": "a", "messages": ["a"]},
        {"item_id": "b", "messages": ["b"]},
    ]
    rows = order_v1(v2, v1)
    assert [row["item_id"] for row in rows] == ["b", "a"]
    assert all(row["v1_item_id"] == row["item_id"] for row in rows)
