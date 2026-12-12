"""Strict, source-preserving primitives for new demo/core3 construction.

These are not a dataset-generation queue. Semantic judgments, source split,
quotas, actual templates and the aggregate five-check gate remain mandatory.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, replace

from scripts.reset_fresh_full_accept import replies_valid
from scripts.reset_fresh_strict_source_gate import exact_template
from seahaze.reset.api import add_latest_instruction
from seahaze.reset.checks import norm
from seahaze.reset.core3_hard_gates import contains_phrase
from seahaze.reset.fresh_assembly import assemble_fresh_history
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


def shared_ack(event_id, phase, catalog):
    if (not isinstance(event_id, str) or not event_id or phase not in {"setting", "update"}
            or not isinstance(catalog, list) or len(catalog) < 10
            or any(not isinstance(value, str) or not norm(value) for value in catalog)
            or len({norm(value) for value in catalog}) != len(catalog)):
        raise ValueError("invalid shared acknowledgment catalog")
    digest = hashlib.sha256(f"core3-shared-ack-v1\0{event_id}\0{phase}".encode()).digest()
    return catalog[int.from_bytes(digest[:8], "big") % len(catalog)]


def construct(*, source_messages, events, event_results, probe, acknowledgments, tokenizers):
    """Construct one candidate, reject modified source or premature T3 trigger."""
    if set(tokenizers) != {"qwen", "gemma"}:
        raise ValueError("both actual model templates required")
    assembled = assemble_fresh_history(source_messages=source_messages, events=events,
                                        event_results=event_results, probe=probe)
    source_indices = assembled["source_message_indices"]
    if len(source_indices) != len(source_messages):
        raise ValueError("source position coverage mismatch")
    # The legacy assembly helper rewrites T3/T4/T6 source replies; this new
    # pipeline instead restores every original source message and verifies it.
    for index, message in zip(source_indices, source_messages, strict=True):
        assembled["messages"][index] = copy.deepcopy(message)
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
    if [assembled["messages"][i] for i in source_indices] != source_messages:
        raise ValueError("original source changed")
    serialized = [{**asdict(event), "reset_type": event.reset_type.value,
                   "operation": event.operation.value, "ambiguity": event.ambiguity.value} for event in events]
    row = {"events": serialized, "assembled": assembled, "event_results": copy.deepcopy(event_results)}
    if not replies_valid(row):
        raise ValueError("unaltered source replies violate the event rules")
    for tokenizer in tokenizers.values():
        for messages in (assembled["messages"], add_latest_instruction(assembled["messages"])):
            if not exact_template(tokenizer, messages):
                raise ValueError("actual behavior template changed the history")
    return row
