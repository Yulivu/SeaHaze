"""Assemble fresh histories only after every event result is available.

This is an assembly primitive, not the final model-input or judge gate. It
does not read datasets or call a model. Callers must independently verify the
source split, final chat-template input, semantic judges and pilot quotas.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import replace

from seahaze.reset.checks import norm, words
from seahaze.reset.construction import EventPlan
from seahaze.reset.design import is_valid_p7_type_operation
from seahaze.reset.history_v2 import HistorySetting, _is_active, rewrite_messages
from seahaze.reset.invalid_legacy_audit import contains_slot
from seahaze.reset.types import Ambiguity, Operation, ResetType

_GENERATION_MARKER = re.compile(r"\[\[\s*GENERATE", re.IGNORECASE)
_CHANGED = {Operation.REVOKE, Operation.REVISE, Operation.MENTION}


def _clean_text(value):
    return (isinstance(value, str) and bool(value.strip())
            and not _GENERATION_MARKER.search(value) and not contains_slot(value))


def _check_source(messages):
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("invalid fresh source messages")
    for index, message in enumerate(messages):
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or not _clean_text(message["content"])
                or message["role"] not in ({"system"} if index == 0 else {"user", "assistant"})):
            raise ValueError("invalid or unresolved fresh source message")


def _validate_event(event):
    if not isinstance(event, EventPlan):
        raise ValueError("invalid fresh event")
    if not isinstance(event.reset_type, ResetType) or not isinstance(event.operation, Operation):
        raise ValueError("invalid fresh event type")
    kind, op, ambiguity = event.reset_type.value, event.operation.value, event.ambiguity
    if (not is_valid_p7_type_operation(kind, op) or not isinstance(ambiguity, Ambiguity)
            or not _clean_text(event.setting_id) or not _clean_text(event.setting_text)
            or event.update_text != "" or not _clean_text(event.old_value)
            or not norm(event.old_value)
            or f" {norm(event.old_value)} " not in f" {norm(event.setting_text)} "):
        raise ValueError("invalid fresh event or unresolved preassembled update")
    for position in (event.setting_position, event.update_position):
        if isinstance(position, bool) or not isinstance(position, (int, float)) or not math.isfinite(position):
            raise ValueError("invalid fresh event position")
    if not 0 <= event.setting_position < event.update_position <= 1:
        raise ValueError("invalid fresh event ordering")
    if event.operation == Operation.REVISE and (
        not _clean_text(event.new_value) or norm(event.old_value) == norm(event.new_value)
    ):
        raise ValueError("fresh revision values must differ")
    if kind == "T6":
        try:
            if int(event.old_value) <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("invalid fresh word limit") from None


def _resolved_update(event, result):
    if not isinstance(result, dict) or result.get("success") is not True:
        raise ValueError("fresh event result missing or failed")
    expected_source = "deterministic_l0" if event.ambiguity == Ambiguity.L0 else "model"
    if result.get("source") != expected_source:
        raise ValueError("fresh event result source mismatch")
    if expected_source == "model" and (
        result.get("thinking_disabled") is not True or result.get("attempt_count") != 1
        or type(result.get("attempt_count")) is not int
    ):
        raise ValueError("fresh event generation provenance invalid")
    text = result.get("text_private")
    if not _clean_text(text):
        raise ValueError("fresh event result is empty or unresolved")
    normalized = f" {norm(text)} "
    old = norm(event.old_value)
    new = norm(event.new_value or "")
    # Match whole normalized phrases: the T5 language codes, for example,
    # must not be confused with the same letters inside an unrelated word.
    if (not normalized.strip() or len(words(text)) > 40 or f" {old} " in normalized
            or (event.operation == Operation.REVISE and (not new or f" {new} " not in normalized))):
        raise ValueError("fresh event result failed lexical validation")
    return text


def _resolved_targeted_update(event, result):
    """New list-judge protocol lexical gate; independent semantic gates still apply."""
    if event.operation not in {Operation.REVOKE, Operation.REVISE}:
        raise ValueError("targeted protocol supports revoke/revise only")
    if ((event.operation == Operation.REVOKE and event.new_value is not None)
            or (event.operation == Operation.REVISE and event.ambiguity == Ambiguity.L3)):
        raise ValueError("invalid targeted operation or level")
    if (not isinstance(result, dict) or result.get("success") is not True or result.get("source") != "model"
            or result.get("thinking_disabled") is not True or type(result.get("attempt_count")) is not int
            or result["attempt_count"] != 1):
        raise ValueError("targeted generation provenance invalid")
    text = result.get("text_private")
    if not _clean_text(text) or len(words(text)) > 40:
        raise ValueError("targeted update empty, unresolved or over 40 words")
    if event.operation == Operation.REVISE and (not event.new_value or event.new_value not in text):
        raise ValueError("targeted update lacks exact new value")
    if event.ambiguity != Ambiguity.L0:
        forbidden = [event.old_value]
        if event.reset_type in {ResetType.T1, ResetType.T8}:
            trigger = re.search(r'"([^"]+)"', event.setting_text)
            if trigger is None:
                raise ValueError("cannot recover targeted trigger")
            forbidden.append(trigger.group(1))
        if any(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.I) for value in forbidden):
            raise ValueError("targeted update exposes old value or trigger")
    return text


def has_fresh_turn_boundaries(source_messages):
    """Check alternating original turns, including assistant-first PIPPA chats."""
    roles = [message["role"] for message in source_messages[1:]]
    return (len(roles) >= 2 and set(roles) == {"user", "assistant"}
            and all(roles[index] != roles[index + 1] for index in range(len(roles) - 1)))


def _inject_at_turn_boundaries(source_messages, events):
    """Insert pairs before original user turns; the final template gate is mandatory."""
    if not has_fresh_turn_boundaries(source_messages):
        raise ValueError("fresh source does not alternate complete turns")
    boundaries = [index for index in range(1, len(source_messages))
                  if source_messages[index]["role"] == "user"] + [len(source_messages)]
    insertions = {}
    for order, event in enumerate(events):
        target = round(len(source_messages) * event.setting_position)
        start = min(boundaries[:-1], key=lambda index: (abs(index - target), index))
        insertions.setdefault(start, []).append((order, f"{event.setting_id}:setting", event.setting_text,
                                                 "Got it. I will follow that setting."))
        if event.update_text:
            update_target = round(len(source_messages) * event.update_position)
            later = [index for index in boundaries if index > start]
            end = min(later, key=lambda index: (abs(index - update_target), index))
            insertions.setdefault(end, []).append((order, f"{event.setting_id}:update", event.update_text,
                                                   "Understood. I will use the latest version."))
    output, positions = [], {}
    for index in range(len(source_messages) + 1):
        for _, key, text, acknowledgment in sorted(insertions.get(index, []), key=lambda entry: entry[0]):
            positions[key] = len(output)
            output.extend(({"role": "user", "content": text}, {"role": "assistant", "content": acknowledgment}))
        if index < len(source_messages):
            output.append(copy.deepcopy(source_messages[index]))
    return output, positions


def _enforce_fresh_word_limits(messages, metadata, source_indices):
    """Apply the final T6 cap after any T3 prefix, using the scorer's word count."""
    probe = len(messages) - 1
    for index in source_indices:
        message = messages[index]
        if message["role"] != "assistant":
            continue
        limits = [int(setting.old_value) for setting in metadata if setting.reset_type == "T6"
                  and _is_active(setting, index, probe_index=probe)[0]]
        if not limits or len(words(message["content"])) <= min(limits):
            continue
        text, limit = message["content"], min(limits)
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(words(text[:mid])) <= limit:
                lo = mid
            else:
                hi = mid - 1
        message["content"] = text[:lo].rstrip()


def assemble_fresh_history(*, source_messages, events, event_results, probe, protocol="legacy"):
    """Return a fresh history; no placeholder-bearing history is ever built.

    `events` have no update text. Every change/mention event has exactly one
    resolved result, keyed by its setting ID. Failed attempts must be replaced
    by independently generated and judged event seeds before assembly.
    """
    if protocol not in {"legacy", "targeted_v1"}:
        raise ValueError("unknown assembly protocol")
    _check_source(source_messages)
    if not isinstance(events, list) or not events or not _clean_text(probe):
        raise ValueError("fresh events or probe missing")
    if not isinstance(event_results, dict):
        raise ValueError("fresh event results missing")
    for event in events:
        _validate_event(event)
    ids = [event.setting_id for event in events]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate fresh event ID")
    required = {event.setting_id for event in events if event.operation in _CHANGED}
    if set(event_results) != required:
        raise ValueError("fresh event result coverage mismatch")
    def resolve(event):
        if protocol == "targeted_v1" and event.operation in {Operation.REVOKE, Operation.REVISE}:
            return _resolved_targeted_update(event, event_results[event.setting_id])
        return _resolved_update(event, event_results[event.setting_id])

    resolved = [replace(event, update_text=resolve(event)) if event.operation in _CHANGED else replace(event)
                for event in events]

    messages, indices = _inject_at_turn_boundaries(source_messages, resolved)
    messages.append({"role": "user", "content": probe})
    inserted = set()
    metadata = []
    for event in resolved:
        start = indices[f"{event.setting_id}:setting"]
        update = indices.get(f"{event.setting_id}:update")
        if update is not None and update <= start + 1:
            raise ValueError("fresh event update precedes its setting")
        for index in (start, update):
            if index is None:
                continue
            if index in inserted or index + 1 in inserted or index + 1 >= len(messages) - 1:
                raise ValueError("overlapping fresh event positions")
            inserted.update((index, index + 1))
        metadata.append(HistorySetting(event.setting_id, event.reset_type.value, event.operation.value,
                                       start, update, event.old_value, event.new_value or ""))
    source_indices = [i for i in range(len(messages) - 1) if i not in inserted]
    if [messages[i] for i in source_indices] != source_messages:
        raise ValueError("fresh source content or ordering changed")
    # Only active T3/T4/T6 source assistant messages may be rewritten.
    rewritten = rewrite_messages(messages, metadata)
    for index in inserted:
        if messages[index]["role"] == "assistant":
            rewritten[index] = copy.deepcopy(messages[index])
    _enforce_fresh_word_limits(rewritten, metadata, source_indices)
    if any(not _clean_text(message["content"]) for message in rewritten):
        raise ValueError("fresh history contains unresolved text")
    positions = [{"setting_id": entry.setting_id, "setting_message_index": entry.setting_index,
                  "update_message_index": entry.update_index} for entry in metadata]
    truth = [{"setting_id": entry.setting_id, "operation": entry.operation,
              "setting_message_index": entry.setting_index, "update_message_index": entry.update_index}
             for entry in metadata]
    return {"messages": rewritten, "event_positions": positions, "truth_events": truth,
            "source_message_indices": source_indices, "probe_message_index": len(rewritten) - 1,
            "generation_complete": True}
