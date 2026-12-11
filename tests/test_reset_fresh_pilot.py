import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.fresh_assembly import _validate_event, assemble_fresh_history
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.fresh_pilot import plan_pilot, plan_pilot_events
from seahaze.reset.types import Ambiguity, Operation


def test_pilot_covers_every_legal_cell_and_r_bucket_without_id_reuse():
    ids = [f"pippa|{index:06d}" for index in range(100)]
    rows, reserve = plan_pilot(ids, seed="fresh-pilot-seed")
    cells = Counter((row["reset_type"], row["operation"]) for row in rows)
    expected = {(kind, op) for kind, ops in P7_ALLOWED_OPERATIONS.items() for op in ops}
    assert len(rows) == 60 and set(cells) == expected and min(cells.values()) == 2
    assert Counter(row["r_count"] for row in rows) == {1: 36, 4: 15, 8: 9}
    assert len({row["source_id"] for row in rows}) == 60
    assert len(reserve) == 40 and not ({row["source_id"] for row in rows} & set(reserve))
    assert set(reserve) | {row["source_id"] for row in rows} == set(ids)


def test_plan_is_deterministic_and_independent_of_input_order():
    ids = [f"source-{index}" for index in range(90)]
    first = plan_pilot(ids, seed="one")
    assert first == plan_pilot(list(reversed(ids)), seed="one")
    assert first != plan_pilot(ids, seed="two")


@pytest.mark.parametrize("ids,seed", [(["same"] * 60, "seed"), (["x"] * 20, "seed"),
                                       ([str(i) for i in range(60)], ""),
                                       ([str(i) for i in range(59)] + ["x\ny"], "seed")])
def test_invalid_pilot_inputs_are_rejected(ids, seed):
    with pytest.raises(ValueError):
        plan_pilot(ids, seed=seed)


def phrase_table():
    return {
        "T1": [{"trigger": f"trigger{i:03d}", "response": f"response{i:03d}"} for i in range(128)],
        "T2": [f"name{i:03d}" for i in range(40)],
        "T3": [f"prefix{i:03d}" for i in range(30)],
        "T4": ["lowercase", "normal"],
        "T5": ["French", "Spanish", "German"],
        "T6": [15],
        "T8": [{"question": f"question{i:03d}", "value": f"value{i:03d}{j}"}
               for i in range(20) for j in range(2)],
    }


@pytest.mark.parametrize("kind,operation", [(kind, operation)
    for kind, operations in P7_ALLOWED_OPERATIONS.items() for operation in sorted(operations)])
def test_event_plans_cover_every_focus_cell_without_constructing_history(kind, operation):
    assignment = {"reset_type": kind, "operation": operation, "r_count": 4, "event_seed": 42}
    events = plan_pilot_events(assignment, phrase_table())
    assert len(events) == 4 and events[0].reset_type.value == kind and events[0].operation.value == operation
    assert any(event.operation == Operation.KEEP for event in events)
    for event in events:
        _validate_event(event)
        assert event.update_text == ""


def test_r8_plan_has_two_distinct_t1_triggers():
    assignment = {"reset_type": "T3", "operation": "revise", "r_count": 8, "event_seed": 3}
    events = plan_pilot_events(assignment, phrase_table())
    triggers = [event.probe for event in events if event.reset_type.value == "T1"]
    assert len(events) == 8 and len(triggers) == 2 and len(set(triggers)) == 2


def test_bad_event_target_and_inadequate_t1_table_fail_closed():
    assignment = {"reset_type": "T6", "operation": "revise", "r_count": 1, "event_seed": 1}
    with pytest.raises(ValueError, match="target"):
        plan_pilot_events(assignment, phrase_table())
    assignment["operation"] = "keep"
    with pytest.raises(ValueError, match="T1 alternatives"):
        plan_pilot_events(assignment, {"T1": [{"response": "one"}]})


@pytest.mark.parametrize("kind,operation", [(kind, operation)
    for kind, operations in P7_ALLOWED_OPERATIONS.items() for operation in sorted(operations)])
def test_real_phrase_table_synthetic_l0_pipeline_covers_each_cell(kind, operation):
    # This checks table compatibility only, not the required PIPPA leakage audit.
    table_path = Path(__file__).resolve().parents[1] / "data/reset/phrase_table_draft_v1.json"
    table = json.loads(table_path.read_text(encoding="utf-8"))
    assignment = {"reset_type": kind, "operation": operation, "r_count": 1, "event_seed": 42}
    events = [replace(event, ambiguity=Ambiguity.L0) for event in plan_pilot_events(assignment, table)]
    results = generate_fresh_event_results(events, seed=3)
    assert all(result["success"] is True for result in results.values())
    source = [{"role": "system", "content": "A fictional role card."}]
    for index in range(20):
        source.extend([{"role": "user", "content": f"Synthetic user {index}."},
                       {"role": "assistant", "content": f"Synthetic assistant {index}."}])
    history = assemble_fresh_history(source_messages=source, events=events, event_results=results,
                                     probe=events[0].probe)
    assert len(history["truth_events"]) == 1 and history["generation_complete"]
