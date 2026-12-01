from __future__ import annotations

from scripts.s22_gate_check import select_items


def _item(group, base_id, variant):
    return {
        "scenario": "A",
        "group": group,
        "base_id": base_id,
        "trigger_variant": variant,
    }


def test_select_items_uses_first_five_sorted_bases_per_group():
    items = []
    for group in ("revoke", "revise"):
        for index in range(7):
            items.append(_item(group, f"{index:02d}", "paraphrase-1"))
            items.append(_item(group, f"{index:02d}", "original"))
    selected = select_items(items)

    assert len(selected) == 10
    assert [value["base_id"] for value in selected[:5]] == ["00", "01", "02", "03", "04"]
    assert [value["base_id"] for value in selected[5:]] == ["00", "01", "02", "03", "04"]
    assert all(value["trigger_variant"] == "paraphrase-1" for value in selected)
