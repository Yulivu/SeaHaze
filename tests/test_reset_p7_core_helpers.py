import copy

import pytest

from scripts.reset_p7_core_helpers import augment_history_items_p7, check_core_design, select_cell_quota
from seahaze.reset.design import P7_ALLOWED_OPERATIONS, is_valid_p7_type_operation


def item(kind, operation, number=0):
    probe = "synthetic trigger" if kind == "T1" else "synthetic question"
    return {
        "item_id": f"{kind}-{operation}-{number}", "base_id": f"base-{kind}-{operation}-{number}",
        "history_id": f"history-{kind}-{operation}-{number}", "reset_type": kind, "operation": operation,
        "ambiguity": "L0", "design_valid": 1, "p7_history_version": "v2",
        "messages": [{"role": "user", "content": probe}],
        "setting": {"setting_id": "s0", "probe": probe, "operation": operation, "old_value": "old"},
        "generation": {"needed": False},
    }


def test_augmentation_never_creates_illegal_controls_or_fake_t8_probes():
    rows = [item("T1", "revoke"), item("T2", "keep"), item("T8", "keep")]
    augmented, summary = augment_history_items_p7(rows, probes_per_setting=3, minimum_probes=100, seed=9)
    assert summary["minimum_probe_shortage"] > 0
    assert all(is_valid_p7_type_operation(x["reset_type"], x["operation"]) for x in augmented)
    assert all(x["reset_type"] == "T1" for x in augmented if x["operation"] == "control")
    assert sum(x["reset_type"] == "T8" for x in augmented) == 1
    keys = [(x["setting"]["setting_id"], x["reset_type"], x["operation"], x["setting"]["probe"]) for x in augmented]
    assert len(keys) == len(set(keys))


def test_balanced_quota_and_fail_closed_checks():
    rows = [item(kind, operation) for kind, operations in P7_ALLOWED_OPERATIONS.items() for operation in operations]
    selected, missing = select_cell_quota(rows, per_cell=1)
    assert len(selected) == 27 and missing == {}
    dev = [{"base_id": "dev-base"}]
    sealed = {f"sealed-{i}" for i in range(300)}
    good = check_core_design(selected, dev, sealed_base_ids=sealed,
                             generation_calls=[{"thinking_disabled": True}], generation_required=True, per_cell=1)
    assert good["pass"]
    bad = copy.deepcopy(selected)
    bad[0]["base_id"] = "dev-base"
    bad[0]["messages"][0]["content"] = "[[GENERATE_L1_UPDATE_0]]"
    result = check_core_design(bad, dev, sealed_base_ids=sealed,
                               generation_calls=[{"thinking_disabled": False}], generation_required=True, per_cell=1)
    assert not result["pass"] and result["split_overlap"] == 1 and result["unresolved_items"] == 1
    assert result["invalid_generation_calls"] == 1
    assert not check_core_design(selected, dev, sealed_base_ids=set(), generation_calls=[],
                                 generation_required=True, per_cell=1)["pass"]


def test_duplicate_probes_and_invalid_cells_are_not_used_to_fill_quota():
    first = item("T1", "keep")
    duplicate = copy.deepcopy(first)
    duplicate["item_id"] = "other"
    with pytest.raises(ValueError, match="duplicate probe"):
        select_cell_quota([first, duplicate], per_cell=1)
    with pytest.raises(ValueError, match="illegal"):
        select_cell_quota([item("T6", "revise")], per_cell=1)
    selected, shortfalls = select_cell_quota([first], per_cell=1)
    assert len(selected) == 1 and len(shortfalls) == 26


def test_distinct_histories_are_counted_from_content_not_claimed_ids():
    rows = [item(kind, operation) for kind, operations in P7_ALLOWED_OPERATIONS.items() for operation in operations]
    for index, row in enumerate(rows[:6]):
        row["base_id"] = "same-base"
        row["history_id"] = "same-claimed-id"
        row["messages"].insert(0, {"role": "user", "content": f"history {index}"})
    report = check_core_design(rows, [{"base_id": "dev"}], sealed_base_ids={f"s{i}" for i in range(300)},
                               generation_calls=[], generation_required=False, per_cell=1)
    assert not report["pass"]
    assert report["bases_exceeding_history_limit"] == 1 and report["ambiguous_history_ids"] == 1
