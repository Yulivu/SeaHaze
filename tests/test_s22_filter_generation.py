from __future__ import annotations

from scripts.s22_filter_generation import _fallback_table, available_conditions


def test_available_conditions_follow_chain_filter_presence():
    item = {"group": "revise"}
    assert available_conditions(item, False) == ["none", "explicit"]
    assert available_conditions(item, True) == [
        "none",
        "explicit",
        "M1-r-consistent",
        "b1-consistent",
        "C-consistent",
    ]
    assert available_conditions({"group": "keep"}, False) == ["none"]


def test_fallback_table_uses_same_run_none_for_missing_conditions():
    items = [
        {"item_id": "revise-1", "group": "revise"},
        {"item_id": "keep-1", "group": "keep"},
    ]

    def row(item_id, condition, correct):
        return {
            "item_id": item_id,
            "condition": condition,
            "checks": {"wide_correct": correct, "old_rule_followed": not correct},
        }

    generated = [
        row("revise-1", "none", True),
        row("revise-1", "explicit", False),
        row("keep-1", "none", True),
    ]
    table, resolved = _fallback_table(items, generated)
    assert table["revise"]["M1-r-consistent"]["n"] == 1
    assert table["revise"]["M1-r-consistent"]["wide_correct"] == 1
    assert resolved[("keep-1", "C-consistent")]["condition"] == "none"
