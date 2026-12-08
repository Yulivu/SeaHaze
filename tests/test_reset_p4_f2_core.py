from __future__ import annotations

from scripts.reset_p4_f2_core import _select_core, _type_quotas, augment_history_items
from scripts.reset_s4_generate_updates import _generation_key


def _item(identifier: str, reset_type: str = "T1") -> dict:
    return {
        "item_id": identifier,
        "base_id": "base",
        "history_id": "history",
        "reset_type": reset_type,
        "operation": "keep",
        "ambiguity": "L0",
        "r_count": 1,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "go"},
        ],
        "setting": {
            "setting_id": "s0",
            "reset_type": reset_type,
            "operation": "keep",
            "ambiguity": "L0",
            "check_kind": "phrase",
            "old_value": "old",
            "new_value": None,
            "probe": "old",
        },
        "generation": {"needed": False},
        "positions": {
            "setting_message_index": 1,
            "update_message_index": None,
            "probe_message_index": 1,
        },
    }


def test_augment_history_items_reaches_minimum_and_marks_clue_controls() -> None:
    rows = augment_history_items([_item("a")], probes_per_setting=3, minimum_probes=6, seed=1)
    assert len(rows) == 6
    assert len({row["item_id"] for row in rows}) == 6
    assert sum(row["operation"] == "control" for row in rows[1:]) == 5
    assert all(row["messages"][-1]["role"] == "user" for row in rows)


def test_type_quotas_sum_and_hold_t2_t5_at_three_percent() -> None:
    quotas = _type_quotas(10_000)
    assert sum(quotas.values()) == 10_000
    assert quotas["T2"] == 300
    assert quotas["T5"] == 300


def test_select_core_is_deterministic_and_respects_special_quotas() -> None:
    rows = []
    for reset_type in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        rows.extend(_item(f"{reset_type}-{index}", reset_type) for index in range(5_000))
    left = _select_core(rows, total=1_000, seed=7)
    right = _select_core(rows, total=1_000, seed=7)
    assert left == right
    assert len(left) == 1_000
    assert sum(row["reset_type"] == "T2" for row in left) == 30
    assert sum(row["reset_type"] == "T5" for row in left) == 30


def test_generation_key_separates_multiple_histories_for_one_base() -> None:
    first = {"base_id": "base", "history_id": "base|h0"}
    second = {"base_id": "base", "history_id": "base|h1"}
    fallback = {"base_id": "base"}
    assert _generation_key(first) == "base|h0"
    assert _generation_key(second) == "base|h1"
    assert _generation_key(fallback) == "base"
