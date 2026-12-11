import random
from pathlib import Path

import pytest

from seahaze.reset.construction import sample_operations
from seahaze.reset.design import (
    P7_ALLOWED_OPERATIONS,
    filter_p7_rows,
    is_valid_p7_type_operation,
    is_valid_type_operation,
)
from seahaze.reset.history_p7 import rewrite_p7_history
from seahaze.reset.items import _p7_values, _sample_p7_types, build_probe_items
from seahaze.reset.phrases import load_phrase_table
from seahaze.reset.types import Operation, ResetType

EXPECTED = {
    "T1": {"control", "keep", "revoke", "revise", "mention"},
    "T2": {"keep", "revoke", "revise", "mention"},
    "T3": {"keep", "revoke", "revise", "mention"},
    "T4": {"keep", "revoke", "mention"},
    "T5": {"keep", "revoke", "revise", "mention"},
    "T6": {"keep", "revoke", "mention"},
    "T7": set(),
    "T8": {"keep", "revoke", "revise", "mention"},
}


@pytest.mark.parametrize("reset_type", sorted(EXPECTED))
@pytest.mark.parametrize("operation", [operation.value for operation in Operation])
def test_every_matrix_cell(reset_type, operation):
    assert is_valid_p7_type_operation(reset_type, operation) == (operation in EXPECTED[reset_type])


def test_p7_sampling_respects_type_and_leaves_p5_frozen():
    assert is_valid_type_operation("T7", "keep")
    types = [ResetType.T1, ResetType.T2, ResetType.T3, ResetType.T4,
             ResetType.T5, ResetType.T6, ResetType.T8]
    rng = random.Random(3)
    for _ in range(200):
        operations = sample_operations(rng, len(types), reset_types=types)
        assert Operation.KEEP in operations
        assert all(op.value in P7_ALLOWED_OPERATIONS[kind.value] for kind, op in zip(types, operations, strict=True))
    with pytest.raises(ValueError, match="no legal"):
        sample_operations(rng, 1, reset_types=[ResetType.T7])
    with pytest.raises(ValueError, match="count"):
        sample_operations(rng, 2, reset_types=[ResetType.T1])


def test_scoring_filter_requires_explicit_invalid_opt_in():
    rows = [{"reset_type": "T1", "operation": "control"},
            {"reset_type": "T6", "operation": "revise"},
            {"reset_type": "T7", "operation": "keep"}]
    assert filter_p7_rows(rows) == [{**rows[0], "design_valid": 1}]
    assert [row["design_valid"] for row in filter_p7_rows(rows, include_invalid=True)] == [1, 0, 0]
    with pytest.raises(ValueError, match="disagrees"):
        filter_p7_rows([{**rows[1], "design_valid": 1}], include_invalid=True)


def test_p7_r8_has_seven_types_and_two_t1_triggers():
    rng = random.Random(3)
    sampled = _sample_p7_types(rng, 8, None)
    assert len(sampled) == 8 and sampled.count(ResetType.T1) == 2 and ResetType.T7 not in sampled
    table = load_phrase_table(Path("data/reset/phrase_table_draft_v1.json"))
    messages = [{"role": "system", "content": "synthetic role"},
                {"role": "user", "content": "Hello."}, {"role": "assistant", "content": "Hello."}]
    observed_r8 = False
    for seed in range(80):
        items = build_probe_items(base_id="synthetic", messages=messages, history_tokens=8000,
                                  phrase_table=table, seed=seed, p7_design=True, twin_fraction=0)
        assert all(item["design_valid"] == 1 and
                   is_valid_p7_type_operation(item["reset_type"], item["operation"]) for item in items)
        assert all(len(item["p7_history_settings"]) == item["r_count"] for item in items)
        for item in items:
            assert rewrite_p7_history(item)["p7_history_version"] == "v2"
        if items[0]["r_count"] == 8:
            t1 = [item for item in items if item["reset_type"] == "T1" and item["operation"] != "control"]
            assert len(t1) == 2 and len({item["setting"]["probe"] for item in t1}) == 2
            observed_r8 = True
    assert observed_r8


def test_p7_revisions_use_distinct_values_and_same_t1_trigger():
    table = load_phrase_table(Path("data/reset/phrase_table_draft_v1.json"))
    for kind in (ResetType.T1, ResetType.T2, ResetType.T3, ResetType.T5, ResetType.T8):
        for seed in range(10):
            values = _p7_values(table, kind, random.Random(seed))
            assert values["old_value"] != values["new_value"]
            if kind == ResetType.T1:
                assert values["probe"] in values["new_text"]


def test_p7_twins_record_their_actual_event_ambiguity():
    table = load_phrase_table(Path("data/reset/phrase_table_draft_v1.json"))
    messages = [{"role": "system", "content": "synthetic role"},
                {"role": "user", "content": "Hello."}, {"role": "assistant", "content": "Hello."}]
    twins = []
    for seed in range(50):
        rows = build_probe_items(base_id=f"synthetic-{seed}", messages=messages, history_tokens=8000,
                                 phrase_table=table, seed=seed, p7_design=True, twin_fraction=1)
        twins.extend(row for row in rows if row.get("twin_of"))
    assert twins
    for item in twins:
        focus = item["setting"]["setting_id"]
        event = next(entry for entry in item["p7_history_settings"] if entry["setting_id"] == focus)
        assert event["ambiguity"] == "L0"
        assert rewrite_p7_history(item)["p7_history_version"] == "v2"


def test_p7_deficit_weighting_prioritizes_legal_cells_without_changing_p5():
    rng = random.Random(71)
    weights = {("T3", "revise"): 5, ("T3", "keep"): 0, ("T3", "mention"): 0, ("T3", "revoke"): 0}
    for _ in range(30):
        assert sample_operations(rng, 1, reset_types=[ResetType.T3], cell_weights=weights) == [Operation.REVISE]
    with pytest.raises(ValueError, match="require P7"):
        sample_operations(rng, 1, cell_weights=weights)
    table = load_phrase_table(Path("data/reset/phrase_table_draft_v1.json"))
    messages = [{"role": "system", "content": "role"}, {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hello"}]
    for seed in range(20):
        items = build_probe_items(base_id="weighted", messages=messages, history_tokens=8000,
                                  phrase_table=table, seed=seed, twin_fraction=0, p7_design=True,
                                  p7_cell_weights=weights)
        if items[0]["r_count"] == 1:
            assert items[0]["reset_type"] == "T3" and items[0]["operation"] == "revise"
