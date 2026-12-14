"""Strict, v2-construction primitives for new demo/core3 construction.

These are not a dataset-generation queue. Semantic judgments, source split,
quotas, actual templates and the aggregate five-check gate remain mandatory.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, replace

from scripts.reset_fresh_full_accept import replies_valid
from scripts.reset_fresh_strict_source_gate import exact_template
from seahaze.reset.api import add_latest_instruction
from seahaze.reset.checks import norm
from seahaze.reset.core3_hard_gates import contains_phrase, shared_ack
from seahaze.reset.core3_source_audit import audit_source_replies, merge_source_turns
from seahaze.reset.fresh_assembly import assemble_fresh_history
from seahaze.reset.history_v2 import HistorySetting, _is_active
from seahaze.reset.types import Operation, ResetType


def strict_events(events, mention_cues):
    """Prepare explicit cues and ensure no replacement value on revocations."""
    if not isinstance(events, list) or not events or not isinstance(mention_cues, dict):
        raise ValueError("events and explicit mention cues required")
    if set(mention_cues) != {e.setting_id for e in events if e.operation == Operation.MENTION}:
        raise ValueError("mention cue coverage mismatch")
    result = []
    for event in events:
        metadata = dict(event.metadata)
        if event.operation == Operation.MENTION:
            cue = mention_cues[event.setting_id]
            if (not isinstance(cue, str) or not norm(cue) or contains_phrase(cue, event.old_value)):
                raise ValueError("invalid cue or cue exposes the old value")
            metadata["mention_cue"] = cue
            # L0 is deterministic; the cue is explicit and remains subject to lexical and semantic checks.
            metadata["l0_update_text"] = f"Regarding {cue}, that earlier setting still applies."
        result.append(replace(event, metadata=metadata,
                              new_value=None if event.operation == Operation.REVOKE else event.new_value,
                              update_position=1.0 if event.reset_type == ResetType.T3
                              and event.operation == Operation.REVISE else event.update_position))
    return result


def construct_history(*, source_messages, events, event_results, probe, acknowledgments, protocol="legacy"):
    """Construct/check history only; does not validate real model templates."""
    source_messages, source_groups = merge_source_turns(source_messages)
    assembled = assemble_fresh_history(source_messages=source_messages, events=events,
                                        event_results=event_results, probe=probe, protocol=protocol)
    source_indices = assembled["source_message_indices"]
    if len(source_indices) != len(source_messages):
        raise ValueError("source position coverage mismatch")
    settings = [HistorySetting(event.setting_id, event.reset_type.value, event.operation.value,
                               position["setting_message_index"], position["update_message_index"],
                               event.old_value, event.new_value or "")
                for event, position in zip(events, assembled["event_positions"], strict=True)]
    for index, original in zip(source_indices, source_messages, strict=True):
        actual = assembled["messages"][index]
        can_rewrite = original["role"] == "assistant" and any(
            setting.reset_type in {"T3", "T4", "T6"}
            and _is_active(setting, index, probe_index=assembled["probe_message_index"])[0]
            for setting in settings)
        if actual != original and (not can_rewrite or set(actual) != set(original)
                                   or actual["role"] != original["role"]):
            raise ValueError("unauthorized source change")
    for event, position in zip(events, assembled["event_positions"], strict=True):
        if position["setting_id"] != event.setting_id:
            raise ValueError("event position mismatch")
        for phase in ("setting", "update"):
            index = position[f"{phase}_message_index"]
            if index is not None:
                assembled["messages"][index + 1]["content"] = shared_ack(event.setting_id, phase, acknowledgments)
        if event.operation == Operation.MENTION:
            cue = event.metadata.get("mention_cue")
            if not contains_phrase(assembled["messages"][position["update_message_index"]]["content"], cue):
                raise ValueError("mention lacks its specified cue")
        if event.reset_type == ResetType.T3 and event.operation == Operation.REVISE:
            update, last = position["update_message_index"], assembled["probe_message_index"]
            if any(message["role"] == "assistant" for message in assembled["messages"][update + 2:last]):
                raise ValueError("T3 revision has an earlier trigger")
    serialized = [{**asdict(event), "reset_type": event.reset_type.value,
                   "operation": event.operation.value, "ambiguity": event.ambiguity.value} for event in events]
    row = {"events": serialized, "assembled": assembled, "event_results": copy.deepcopy(event_results)}
    if not replies_valid(row):
        raise ValueError("constructed source replies violate the event rules")
    source_audit = audit_source_replies(assembled, events, settings)
    if source_audit["conflicts"]:
        first = source_audit["conflicts"][0]
        raise ValueError(f"source_reply_{first['type']}_{first['reason']}")
    row["source_turn_groups"] = source_groups
    row["source_reply_audit"] = source_audit
    return row


def construct(*, source_messages, events, event_results, probe, acknowledgments, tokenizers, protocol="legacy"):
    """Allow only the authorized active T3/T4/T6 source-reply rewrites."""
    if set(tokenizers) != {"qwen", "gemma"}:
        raise ValueError("both actual model templates required")
    row = construct_history(source_messages=source_messages, events=events, event_results=event_results,
                            probe=probe, acknowledgments=acknowledgments, protocol=protocol)
    for tokenizer in tokenizers.values():
        for messages in (row["assembled"]["messages"], add_latest_instruction(row["assembled"]["messages"])):
            if not exact_template(tokenizer, messages):
                raise ValueError("actual behavior template changed the history")
    return row
