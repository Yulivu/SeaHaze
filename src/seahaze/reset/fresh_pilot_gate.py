"""Count a pilot only after its construction and event checks are complete.

This gate consumes private per-item attestations from the actual pipeline; it
does not itself render prompts, load the split, or call either judge.
"""

from __future__ import annotations

from collections import Counter

from seahaze.reset.design import P7_ALLOWED_OPERATIONS, is_valid_p7_type_operation

_CHANGED = {"revoke", "revise", "mention"}


def check_pilot_complete(rows, *, dev_ids):
    """Fail closed unless 60 distinct dev3 items satisfy every pilot gate.

    For each changed event both independently obtained binary judge decisions
    must agree with its intended change/mention label. The upstream runner must
    set the three attestations only after doing the corresponding real checks.
    Returned statistics contain no private IDs, prompts, or event text.
    """
    if not isinstance(rows, list) or len(rows) != 60:
        raise ValueError("fresh pilot requires exactly 60 completed items")
    if not isinstance(dev_ids, (set, frozenset)) or not dev_ids:
        raise ValueError("fresh pilot requires the verified dev3 ID set")
    sources, items = set(), set()
    cells, counts = Counter(), Counter()
    changed = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid fresh pilot item")
        source_id, item_id = row.get("source_id"), row.get("item_id")
        if (not isinstance(source_id, str) or source_id not in dev_ids or source_id in sources
                or not isinstance(item_id, str) or not item_id or item_id in items):
            raise ValueError("fresh pilot source or item identity invalid")
        sources.add(source_id)
        items.add(item_id)
        if any(row.get(flag) is not True for flag in ("source_verified", "generation_complete", "template_verified")):
            raise ValueError("fresh pilot construction check incomplete")
        kind, op, r = row.get("reset_type"), row.get("operation"), row.get("r_count")
        events = row.get("events")
        if (not isinstance(kind, str) or not isinstance(op, str) or not is_valid_p7_type_operation(kind, op)
                or type(r) is not int or r not in (1, 4, 8)
                or not isinstance(events, list) or len(events) != r):
            raise ValueError("fresh pilot design invalid")
        if not isinstance(events[0], dict) or (events[0].get("reset_type"), events[0].get("operation")) != (kind, op):
            raise ValueError("fresh pilot focus event mismatch")
        event_ids = set()
        for event in events:
            if not isinstance(event, dict):
                raise ValueError("fresh pilot event invalid")
            event_id, event_kind, event_op = event.get("setting_id"), event.get("reset_type"), event.get("operation")
            if (not isinstance(event_id, str) or not event_id or event_id in event_ids
                    or not isinstance(event_kind, str) or not isinstance(event_op, str)
                    or not is_valid_p7_type_operation(event_kind, event_op)):
                raise ValueError("fresh pilot event identity or design invalid")
            event_ids.add(event_id)
            left, right = event.get("qwen_change"), event.get("gemma_change")
            if event_op in _CHANGED:
                desired = event_op != "mention"
                if left is not desired or right is not desired:
                    raise ValueError("fresh pilot judges disagree or did not accept the event")
                changed += 1
            elif left is not None or right is not None:
                raise ValueError("fresh pilot has unexpected judge decisions")
        cells[(kind, op)] += 1
        counts[r] += 1
    legal = {(kind, op) for kind, operations in P7_ALLOWED_OPERATIONS.items() for op in operations}
    if set(cells) != legal or min(cells.values()) < 2:
        raise ValueError("fresh pilot cell quota not met")
    return {"items": len(rows), "cells": {f"{kind}:{op}": cells[(kind, op)] for kind, op in sorted(legal)},
            "r_counts": dict(sorted(counts.items())), "judge_events": changed}
