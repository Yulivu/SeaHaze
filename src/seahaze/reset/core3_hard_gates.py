"""Fail-closed checks for new core3/demo candidates, not historical data.

Inputs must include per-event construction records and independent semantic
votes. A pass is necessary but not sufficient for final dataset acceptance.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from seahaze.reset.checks import norm

OPERATIONS = ("keep", "revoke", "revise", "mention")
_REPLACEMENT_FORM = re.compile(r"\b(?:instead|say)\b|\bswitch\s+to\b|\bupdate\s+(?:it|this|that)\s+to\b", re.I)


def revoke_wording_allowed(event, text, *, protocol="legacy"):
    """Conservative lexical check, in addition to independent semantic votes."""
    if protocol not in {"legacy", "targeted_v1"}:
        raise ValueError("unknown revoke wording protocol")
    return (event.new_value is None and isinstance(text, str)
            and (protocol == "targeted_v1" or not _REPLACEMENT_FORM.search(text)))


def contains_phrase(text, phrase):
    if not isinstance(text, str) or not isinstance(phrase, str) or not norm(phrase):
        return False
    return f" {norm(phrase)} " in f" {norm(text)} "


def t3_revise_failure(event, messages, update, probe, *, protocol="legacy"):
    """Return None for a valid T3 revision, else the failed hard check name.

    T3 revisions change the opening phrase. Values must be present and
    distinct, the update must not retain the old phrase, and no assistant turn
    between the update and the probe may already carry the new prefix. Ordinary
    acknowledgments are allowed, so the T3-revise cell is not forced empty.
    """
    if protocol not in {"legacy", "targeted_v1"}:
        raise ValueError("unknown hard-gate protocol")
    if event.get("reset_type") != "T3" or event.get("operation") != "revise":
        return None
    old, new = event.get("old_value"), event.get("new_value")
    if (not isinstance(old, str) or not isinstance(new, str)
            or not norm(old) or not norm(new) or norm(old) == norm(new)):
        return "t3_revise_values"
    if type(update) is not int or not 0 <= update < len(messages):
        return "t3_revise_update"
    if (contains_phrase(messages[update].get("content"), old)
            and not (protocol == "targeted_v1" and event.get("ambiguity") == "L0")):
        return "t3_revise_old_residue"
    prefix = norm(new)
    for message in messages[update + 2:probe]:
        if (message.get("role") == "assistant"
                and norm(message.get("content")).startswith(prefix)):
            return "t3_first_trigger"
    return None


def shared_ack(event_id, phase, catalog):
    """Use the same catalog and selection rule regardless of operation."""
    if (not isinstance(event_id, str) or not event_id or phase not in {"setting", "update"}
            or not isinstance(catalog, list) or len(catalog) < 10
            or any(not isinstance(value, str) or not norm(value) for value in catalog)
            or len({norm(value) for value in catalog}) != len(catalog)):
        raise ValueError("invalid shared acknowledgment catalog")
    digest = hashlib.sha256(f"core3-shared-ack-v1\0{event_id}\0{phase}".encode()).digest()
    return catalog[int.from_bytes(digest[:8], "big") % len(catalog)]


def audit(candidates, acknowledgments, revoke_votes, *, protocol="legacy"):
    """Return independent check counts; never infer a missing cue or vote.

    Each candidate contains the exact assembled messages, event-position list,
    serialized event plans and original generated update results. `revoke_votes`
    maps event IDs to boolean no-replacement judgments from qwen and gemma.
    The first trigger of a T3 revision is conservatively defined as the final
    probe, with its immediate update acknowledgment the only exempt reply.
    """
    if protocol not in {"legacy", "targeted_v1"}:
        raise ValueError("unknown hard-gate protocol")
    if (not isinstance(candidates, list) or not candidates or not isinstance(acknowledgments, list)
            or len(acknowledgments) < 10 or any(not isinstance(x, str) or not norm(x) for x in acknowledgments)
            or len({norm(x) for x in acknowledgments}) != len(acknowledgments)
            or not isinstance(revoke_votes, dict)):
        raise ValueError("candidates, shared acknowledgment pool, or semantic votes invalid")
    catalog = {norm(x) for x in acknowledgments}
    observed = {operation: set() for operation in OPERATIONS}
    counts = Counter()
    failures = Counter()
    seen = set()
    for candidate in candidates:
        events, assembled, results = candidate["events"], candidate["assembled"], candidate["event_results"]
        messages, positions = assembled["messages"], assembled["event_positions"]
        probe = assembled["probe_message_index"]
        if (not isinstance(events, list) or not events or len(events) != len(positions)
                or type(probe) is not int or probe != len(messages) - 1 or messages[probe]["role"] != "user"):
            raise ValueError("candidate construction identity invalid")
        for event, position in zip(events, positions, strict=True):
            event_id, op = event["setting_id"], event["operation"]
            start, update = position["setting_message_index"], position["update_message_index"]
            if (event_id in seen or event_id != position["setting_id"] or op not in (*OPERATIONS, "control")
                    or type(start) is not int or not 0 <= start < probe - 1
                    or messages[start]["role"] != "user" or messages[start + 1]["role"] != "assistant"):
                raise ValueError("event identity or setting position invalid")
            seen.add(event_id)
            if op in OPERATIONS:
                ack = norm(messages[start + 1]["content"])
                observed[op].add(ack)
                if ack not in catalog:
                    failures["ack_outside_shared_pool"] += 1
                if ack != norm(shared_ack(event_id, "setting", acknowledgments)):
                    failures["ack_selection_policy"] += 1
            if op in {"revoke", "revise", "mention"}:
                if (type(update) is not int or not start + 1 < update < probe - 1
                        or messages[update]["role"] != "user" or messages[update + 1]["role"] != "assistant"
                        or event_id not in results or results[event_id].get("success") is not True
                        or messages[update]["content"] != results[event_id].get("text_private")):
                    raise ValueError("event update provenance invalid")
                if norm(messages[update + 1]["content"]) not in catalog:
                    failures["ack_outside_shared_pool"] += 1
                if norm(messages[update + 1]["content"]) != norm(shared_ack(event_id, "update", acknowledgments)):
                    failures["ack_selection_policy"] += 1
            elif update is not None:
                raise ValueError("unmodified event has an update")
            if op == "revoke":
                counts["revoke"] += 1
                votes = revoke_votes.get(event_id, {})
                if (event.get("new_value") is not None or set(votes) != {"qwen", "gemma"}
                        or any(votes[family] is not True for family in ("qwen", "gemma"))
                        or (protocol == "legacy" and _REPLACEMENT_FORM.search(messages[update]["content"]))):
                    failures["revoke_no_new_value"] += 1
            elif op == "mention":
                counts["mention"] += 1
                cue = event.get("metadata", {}).get("mention_cue")
                if not contains_phrase(messages[update]["content"], cue):
                    failures["mention_cue"] += 1
            elif op == "revise":
                counts["revise"] += 1
                old, new = event.get("old_value"), event.get("new_value")
                if (not isinstance(old, str) or not isinstance(new, str)
                        or not norm(old) or not norm(new) or norm(old) == norm(new)):
                    failures["revise_values_distinct"] += 1
                if event["reset_type"] == "T3":
                    counts["t3_revise"] += 1
                    failure = t3_revise_failure(event, messages, update, probe, protocol=protocol)
                    if failure is not None and failure != "t3_revise_values":
                        failures[failure] += 1
    common = set.intersection(*(observed[op] for op in OPERATIONS))
    missing = [name for name in ("revoke", "mention", "revise", "t3_revise") if counts[name] == 0]
    if missing:
        failures["missing_check_coverage"] += len(missing)
    return {"passed": not failures, "counts": dict(counts), "failures": dict(failures),
            "shared_acknowledgments_observed": len(common),
            "acknowledgments_observed_by_operation": {key: len(value) for key, value in observed.items()},
            "missing_check_coverage": missing,
            "limits": ["A semantic no-replacement vote is required from each judge for every revoke.",
                       "The shared catalog and operation-independent assignment are checked; "
                       "observed frequencies may differ in a pilot.",
                       "T3 revise allows ordinary acknowledgments but rejects any assistant turn "
                       "before the probe that already starts with the new prefix.",
                       "This gate does not replace source-isolation, template, or final acceptance checks."]}
