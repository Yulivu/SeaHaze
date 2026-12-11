"""Plan the 60-item fresh pilot without opening source dialogues or models."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from seahaze.reset.construction import EventPlan, sample_ambiguity, sample_positions
from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.items import _l0_update_text, _p7_values
from seahaze.reset.types import Ambiguity, Operation, ResetType


def _rank(seed, namespace, value):
    data = json.dumps(["fresh-pilot-v1", seed, namespace, value], ensure_ascii=False).encode()
    return hashlib.sha256(data).digest()


def plan_pilot(dev_ids, *, seed):
    """Plan 60 focus items, with two per legal cell and R=1/4/8 coverage.

    Only identifiers are used. The caller must independently verify that the
    list is the newly authorized dev3 split and keep the resulting plan private.
    Unused IDs are returned as replacement candidates, not extra pilot items.
    """
    if not isinstance(seed, str) or not seed.strip():
        raise ValueError("fresh pilot requires a recorded seed")
    values = list(dev_ids)
    if (len(values) < 60
            or any(not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
                   for value in values)
            or len(values) != len(set(values))):
        raise ValueError("fresh pilot requires at least 60 unique identifiers")
    cells = sorted((kind, operation) for kind, operations in P7_ALLOWED_OPERATIONS.items()
                   for operation in operations)
    if len(cells) != 27:
        raise ValueError("unexpected P7 design matrix")
    rng = random.Random(int.from_bytes(_rank(seed, "schedule", "cells"), "big"))
    extra = rng.sample(cells, 6)
    targets = cells * 2 + extra
    rng.shuffle(targets)
    counts = [1] * 36 + [4] * 15 + [8] * 9
    rng.shuffle(counts)
    ordered = sorted(values, key=lambda value: (_rank(seed, "source", value), value))
    assignments = []
    for index, (source_id, cell, r_count) in enumerate(zip(ordered[:60], targets, counts, strict=True)):
        event_seed = int.from_bytes(_rank(seed, "event", source_id)[:8], "big")
        assignments.append({"source_id": source_id, "reset_type": cell[0], "operation": cell[1],
                            "r_count": r_count, "event_seed": event_seed, "pilot_index": index})
    if (len({row["event_seed"] for row in assignments}) != 60
            or min(Counter((row["reset_type"], row["operation"]) for row in assignments).values()) < 2):
        raise ValueError("fresh pilot allocation invariant failed")
    return assignments, ordered[60:]


def plan_pilot_events(assignment, phrase_table):
    """Create event plans for one focus item without constructing its history.

    Other events in an R>1 history use legal cells, and at least one is keep.
    R=8 uses two different T1 triggers as in the P7 construction. A collision
    fails this plan; it is not silently retried with the same event seed.
    """
    if not isinstance(assignment, dict) or not isinstance(phrase_table, dict):
        raise ValueError("invalid fresh pilot assignment")
    kind, operation = assignment.get("reset_type"), assignment.get("operation")
    r_count, seed = assignment.get("r_count"), assignment.get("event_seed")
    if (operation not in P7_ALLOWED_OPERATIONS.get(kind, ()) or type(r_count) is not int
            or r_count not in (1, 4, 8) or type(seed) is not int):
        raise ValueError("invalid fresh pilot target")
    t1 = phrase_table.get("T1")
    if not isinstance(t1, list) or len(t1) < 2 or len({str(row.get("response"))
                                                       for row in t1 if isinstance(row, dict)}) < 2:
        raise ValueError("fresh pilot requires distinct T1 alternatives")
    rng = random.Random(seed)
    remaining = [ResetType(value) for value in P7_ALLOWED_OPERATIONS]
    if r_count == 8:
        remaining.append(ResetType.T1)
    focus = ResetType(kind)
    remaining.remove(focus)
    selected = [focus, *rng.sample(remaining, r_count - 1)]
    operations = [Operation(operation)]
    for index, reset_type in enumerate(selected[1:]):
        legal = sorted(P7_ALLOWED_OPERATIONS[reset_type.value] - {"control"})
        chosen = "keep" if index == 0 and operations[0] != Operation.KEEP else rng.choice(legal)
        operations.append(Operation(chosen))
    positions = sample_positions(rng, r_count)
    events = []
    seen_t1 = set()
    for index, (reset_type, op, (setting_position, update_position)) in enumerate(
        zip(selected, operations, positions, strict=True)
    ):
        values = _p7_values(phrase_table, reset_type, rng)
        if reset_type == ResetType.T1:
            trigger = values["probe"].casefold()
            if trigger in seen_t1:
                raise ValueError("fresh pilot T1 triggers collide")
            seen_t1.add(trigger)
        ambiguity = Ambiguity.L0 if op == Operation.CONTROL else sample_ambiguity(rng, op)
        probe = "The weather is calm today." if op == Operation.CONTROL else values["probe"]
        events.append(EventPlan(setting_id=f"s{index}", reset_type=reset_type, operation=op,
                                ambiguity=ambiguity, setting_position=setting_position,
                                update_position=update_position, setting_text=values["setting_text"],
                                probe=probe, old_value=values["old_value"], new_value=values["new_value"],
                                metadata={"l0_update_text": _l0_update_text(op, values, reset_type)}))
    return events
