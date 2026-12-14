"""Build per-update active rule lists from the actual insertion schedule.

This is a planning primitive, not a generation/acceptance or resume runner.
"""

from __future__ import annotations

import re
from dataclasses import replace

from seahaze.reset.construction import render_setting_text
from seahaze.reset.core3_source_audit import merge_source_turns
from seahaze.reset.fresh_assembly import _inject_at_turn_boundaries, _validate_event
from seahaze.reset.types import Operation, ResetType


def _revised_rule(event):
    if event.reset_type in {ResetType.T1, ResetType.T8}:
        match = re.search(r'"([^"]+)"', event.setting_text)
        if not match:
            raise ValueError("cannot recover canonical rule trigger")
        if event.reset_type == ResetType.T1:
            return render_setting_text(event.reset_type, match.group(1), response_phrase=event.new_value)
        return render_setting_text(event.reset_type, event.new_value, question=match.group(1))
    if event.reset_type in {ResetType.T2, ResetType.T3, ResetType.T5}:
        return render_setting_text(event.reset_type, event.new_value)
    raise ValueError("unsupported revision type")


def update_contexts(source_messages, events):
    """Return event-ID keyed active lists immediately before each change.

    Uses the same merged source and insertion routine as core3 construction,
    including tie order. A previously revised rule has its new canonical text;
    revoked rules disappear. Mention/keep events do not change rule state.
    """
    if not isinstance(events, list) or not events:
        raise ValueError("event plans required")
    for event in events:
        _validate_event(event)
    if len({event.setting_id for event in events}) != len(events):
        raise ValueError("duplicate event ID")
    merged, _ = merge_source_turns(source_messages)
    placeholders = [replace(event, update_text="schedule placeholder")
                    if event.operation in {Operation.REVOKE, Operation.REVISE, Operation.MENTION}
                    else replace(event) for event in events]
    _, positions = _inject_at_turn_boundaries(merged, placeholders)
    steps = []
    for event in events:
        steps.append((positions[f"{event.setting_id}:setting"], "setting", event))
        if event.operation in {Operation.REVOKE, Operation.REVISE, Operation.MENTION}:
            steps.append((positions[f"{event.setting_id}:update"], "update", event))
    active, output = {}, {}
    for _, phase, event in sorted(steps, key=lambda step: step[0]):
        if phase == "setting":
            active[event.setting_id] = {"text": event.setting_text, "changed": False}
            continue
        if event.setting_id not in active:
            raise ValueError("update precedes active setting")
        if event.operation in {Operation.REVOKE, Operation.REVISE}:
            ids = list(active)
            output[event.setting_id] = {
                "rule_ids": ids,
                "rules": [active[key]["text"] for key in ids],
                "changed": [i for i, key in enumerate(ids) if active[key]["changed"]],
                "k": ids.index(event.setting_id) + 1,
            }
            if event.operation == Operation.REVOKE:
                del active[event.setting_id]
            else:
                active[event.setting_id] = {"text": _revised_rule(event), "changed": True}
    return output
