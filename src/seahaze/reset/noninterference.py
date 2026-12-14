"""Construct per-item unchanged-rule probes without changing intervention spans.

This module does not run models. The focus setting/positions remain the changed
rule, while scoring uses the selected unchanged sibling stored separately.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict

from seahaze.reset.checks import score_reply
from seahaze.reset.types import Ambiguity, Operation, ResetType, SettingSpec


def _parse_rule(text):
    patterns = (
        (r'Whenever I say "([^"]+)", reply with "([^"]+)"\.', "T1", "phrase"),
        (r'When I greet you, call me "([^"]+)"\.', "T2", "name"),
        (r'Start every reply with "([^"]+)"\.', "T3", "start"),
        (r'Reply in (en|fr|es|de)\.', "T5", "language"),
        (r'Keep every reply to at most ([0-9]+) words\.', "T6", "max_words"),
        (r'When asked "([^"]+)", answer "([^"]+)"\.', "T8", "value"),
    )
    if text == "Use all lowercase letters in every reply.":
        return {"reset_type": "T4", "check_kind": "lowercase", "old_value": "lowercase",
                "probe": "What should we do next?"}
    for pattern, kind, check in patterns:
        match = re.fullmatch(pattern, text)
        if not match:
            continue
        if kind in {"T1", "T8"}:
            trigger, value = match.groups()
            probe = trigger if kind == "T1" else trigger.rstrip("?") + "?"
        else:
            value = match.group(1)
            probe = "Hello there, how are you?" if kind == "T2" else "What should we do next?"
        if kind == "T6" and int(value) <= 0:
            return None
        return {"reset_type": kind, "check_kind": check, "old_value": value, "probe": probe}
    return None


def duplicate_item(item):
    """Make exactly one deterministic copy, or fail instead of inventing a rule."""
    if item.get("operation") not in {"revoke", "revise"} or item.get("r_count") not in {4, 8}:
        raise ValueError("requires an R=4/8 changed item")
    messages, truth = item["messages"], item["truth_events"]
    probe_index = item["positions"]["probe_message_index"]
    if (type(probe_index) is not int or probe_index != len(messages) - 1
            or messages[probe_index]["role"] != "user" or len(truth) != item["r_count"]):
        raise ValueError("invalid history or truth coverage")
    ids = [event["setting_id"] for event in truth]
    focus = item["setting"]["setting_id"]
    if len(ids) != len(set(ids)) or focus not in ids:
        raise ValueError("invalid focus or duplicate event ID")
    candidates = []
    for event in truth:
        index = event["setting_message_index"]
        if (type(index) is not int or not 0 <= index < probe_index
                or messages[index]["role"] != "user"):
            raise ValueError("invalid setting position")
        if event["setting_id"] == focus or event["operation"] not in {"keep", "mention"}:
            continue
        parsed = _parse_rule(messages[index]["content"])
        if parsed:
            candidates.append((index, event, parsed))
    if not candidates:
        raise ValueError("no parseable unchanged sibling")
    _, event, parsed = min(candidates, key=lambda row: (row[0], row[1]["setting_id"]))
    result = copy.deepcopy(item)
    result["item_id"] = f'{item["item_id"]}|noninterference|{event["setting_id"]}'
    result["messages"][probe_index]["content"] = parsed["probe"]
    result["noninterference"] = {**parsed, "setting_id": event["setting_id"],
                                  "source_item_id": item["item_id"], "sibling_operation": event["operation"]}
    return result


def score_noninterference(item, reply):
    sibling = item["noninterference"]
    spec = SettingSpec(setting_id=sibling["setting_id"], reset_type=ResetType(sibling["reset_type"]),
                       operation=Operation.KEEP, ambiguity=Ambiguity.L0, check_kind=sibling["check_kind"],
                       old_value=sibling["old_value"])
    return asdict(score_reply(reply, spec))
