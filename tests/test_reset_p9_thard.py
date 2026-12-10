from __future__ import annotations

from scripts.reset_p9_build_thard import (
    _overlap_value,
    _stratified_sample,
    hard_phrase_table,
)
from scripts.reset_p9_repair_phrase_collision import _replace
from seahaze.reset.phrases import structural_issues


def test_hard_phrase_table_has_new_phrase_mass_and_valid_structure() -> None:
    table = hard_phrase_table(20261211)
    assert structural_issues(table) == []
    assert len(table["T1"]) >= 60
    assert len(table["T2"]) >= 30
    assert len(table["T3"]) >= 30
    assert len(table["T7"]) >= 30
    assert len(table["T8"]) >= 30
    all_values = [
        entry["trigger"]
        for entry in table["T1"]
    ] + [
        entry["response"]
        for entry in table["T1"]
    ] + list(table["T2"]) + list(table["T3"]) + list(table["T7"]) + [
        entry["value"]
        for entry in table["T8"]
    ]
    assert len(all_values) == len(set(all_values))


def test_stratified_sample_is_deterministic_and_balances_cells() -> None:
    rows = []
    for cell in ("T1:keep", "T1:revoke", "T2:keep", "T2:revoke"):
        for index in range(20):
            reset_type, operation = cell.split(":")
            rows.append(
                {
                    "item_id": f"{cell}-{index}",
                    "reset_type": reset_type,
                    "operation": operation,
                }
            )
    first = _stratified_sample(rows, 20, 7)
    second = _stratified_sample(list(reversed(rows)), 20, 7)
    assert first == second
    counts = {
        cell: sum(
            row["reset_type"] == cell.split(":")[0]
            and row["operation"] == cell.split(":")[1]
            for row in first
        )
        for cell in ("T1:keep", "T1:revoke", "T2:keep", "T2:revoke")
    }
    assert max(counts.values()) - min(counts.values()) <= 1


def test_phrase_collision_repair_replaces_nested_item_fields() -> None:
    value = {
        "setting": {"old_value": "oldtoken"},
        "messages": [{"content": "say oldtoken twice oldtoken"}],
    }
    replaced, count = _replace(value, "oldtoken", "newtoken")
    assert count == 3
    assert replaced["setting"]["old_value"] == "newtoken"
    assert replaced["messages"][0]["content"] == "say newtoken twice newtoken"


def test_overlap_value_accepts_either_dictionary_order() -> None:
    assert _overlap_value({"hard__train": 3}, "train", "hard") == 3
    assert _overlap_value({"train__hard": 4}, "train", "hard") == 4
