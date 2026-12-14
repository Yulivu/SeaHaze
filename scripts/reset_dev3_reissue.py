"""Exact historical event replay and candidate-bound targeted judge gates."""

from __future__ import annotations

import copy
from dataclasses import fields, replace

from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_no_replacement import build_jobs as no_replacement_jobs
from seahaze.reset.core3_rule_timeline import _revised_rule
from seahaze.reset.fresh_assembly import _resolved_targeted_update, _validate_event
from seahaze.reset.private_checkpoints import digest
from seahaze.reset.types import Ambiguity, Operation, ResetType
from seahaze.reset.update_prompts import build_active_judge_prompt, build_update_prompt, list_judge_acceptance


def _event(raw):
    if not isinstance(raw, dict) or set(raw) - {field.name for field in fields(EventPlan)}:
        raise ValueError("invalid historical event record")
    try:
        event = EventPlan(**{**raw, "reset_type": ResetType(raw["reset_type"]),
                             "operation": Operation(raw["operation"]), "ambiguity": Ambiguity(raw["ambiguity"])})
        _validate_event(replace(event, update_text=""))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid historical event plan") from exc
    return event


def historical_context(item, records):
    """Replay saved event positions/values; never infer a sibling revision."""
    messages, truth = item["messages"], item["truth_events"]
    focus = item["setting"]["setting_id"]
    focus_update = item["positions"]["update_message_index"]
    if (not isinstance(records, list) or len(records) != len(truth) or len(truth) != item["r_count"]
            or type(focus_update) is not int or not 0 <= focus_update < len(messages) - 1):
        raise ValueError("historical event coverage missing")
    plans = [_event(record) for record in records]
    by_id = {event.setting_id: event for event in plans}
    if len(by_id) != len(plans) or len({row["setting_id"] for row in truth}) != len(truth):
        raise ValueError("duplicate historical event")
    if set(by_id) != {row["setting_id"] for row in truth} or focus not in by_id:
        raise ValueError("historical event identity mismatch")
    steps = []
    for row in truth:
        event = by_id[row["setting_id"]]
        start, update = row["setting_message_index"], row["update_message_index"]
        if (row["operation"] != event.operation.value or type(start) is not int
                or not 0 <= start < len(messages) - 1 or messages[start].get("role") != "user"
                or messages[start].get("content") != event.setting_text):
            raise ValueError("historical setting record mismatch")
        steps.append((start, "setting", event))
        if event.operation in {Operation.REVOKE, Operation.REVISE, Operation.MENTION}:
            if (type(update) is not int or not start < update < len(messages) - 1
                    or messages[update].get("role") != "user" or not event.update_text
                    or messages[update].get("content") != event.update_text):
                raise ValueError("historical generated update record missing or mismatched")
            steps.append((update, "update", event))
        elif update is not None:
            raise ValueError("unmodified event has an update")
        if event.setting_id == focus and (update != focus_update
                or start != item["positions"]["setting_message_index"]
                or event.operation.value != item["operation"] or event.reset_type.value != item["reset_type"]
                or event.ambiguity.value != item["ambiguity"]
                or event.old_value != item["setting"].get("old_value")
                or event.new_value != item["setting"].get("new_value")):
            raise ValueError("focus event record mismatch")
    if len({position for position, _, _ in steps}) != len(steps):
        raise ValueError("overlapping historical event positions")
    active = {}
    for position, phase, event in sorted(steps, key=lambda entry: entry[0]):
        if position >= focus_update:
            break
        if phase == "setting":
            active[event.setting_id] = {"text": event.setting_text, "changed": False}
        elif event.setting_id not in active:
            raise ValueError("historical update precedes active setting")
        elif event.operation == Operation.REVOKE:
            del active[event.setting_id]
        elif event.operation == Operation.REVISE:
            active[event.setting_id] = {"text": _revised_rule(event), "changed": True}
    if focus not in active:
        raise ValueError("focus rule is not active at update")
    ids = list(active)
    event = replace(by_id[focus], update_text="")
    # The legacy pilot sampled a value pair for every operation. Validate both
    # against the archive above, then omit the unused alternative on revocation.
    if event.operation == Operation.REVOKE:
        event = replace(event, new_value=None)
    return event, {"rule_ids": ids, "rules": [active[key]["text"] for key in ids],
                   "changed": [i for i, key in enumerate(ids) if active[key]["changed"]],
                   "k": ids.index(focus) + 1}


def generation_prompt(event, context):
    return build_update_prompt(context["rules"], event.operation.value, k=context["k"],
                               level=event.ambiguity.value, new_value=event.new_value,
                               changed=context["changed"])


def candidate_jobs(event, context, text):
    result = {"success": True, "source": "model", "thinking_disabled": True, "attempt_count": 1,
              "text_private": text}
    _resolved_targeted_update(event, result)
    blind = build_active_judge_prompt(context["rules"], text, changed=context["changed"])
    replacement = None
    if event.operation == Operation.REVOKE:
        replacement = no_replacement_jobs([event], {event.setting_id: result}, protocol="targeted_v1")[0]["messages"]
    return blind, replacement


def _vote(record, *, family, identity, prompt, max_tokens):
    if (not isinstance(record, dict) or record.get("family") != family or record.get("identity") != identity
            or record.get("prompt_sha256") != digest(prompt) or record.get("provider_status") != "stop"
            or type(record.get("output_tokens")) is not int or not 1 <= record["output_tokens"] <= max_tokens
            or not isinstance(record.get("text"), str)):
        raise ValueError("judge vote identity, prompt or output status mismatch")
    return record["text"]


def candidate_verdict(item, event, context, generation, votes, *, judge_identities, prompt=None):
    """Fail closed on missing provenance; b is diagnostic, replacement vote independent."""
    prompt = generation_prompt(event, context) if prompt is None else prompt
    if (not isinstance(prompt, str) or not prompt.strip()
            or not isinstance(generation, dict) or generation.get("prompt_sha256") != digest(prompt)
            or generation.get("provider_status") != "stop" or type(generation.get("output_tokens")) is not int
            or not 1 <= generation["output_tokens"] <= 64 or not isinstance(generation.get("text"), str)):
        raise ValueError("candidate generation provenance mismatch")
    if (set(judge_identities) != {"qwen", "gemma"} or judge_identities["qwen"] == judge_identities["gemma"]
            or set(votes) != {"qwen", "gemma"}):
        raise ValueError("distinct judge identities required")
    text = generation["text"]
    blind, replacement = candidate_jobs(event, context, text)
    numeric = {}
    no_replacement = {}
    for family in ("qwen", "gemma"):
        record = votes[family]
        numeric[family] = _vote(record["list"], family=family, identity=judge_identities[family],
                                prompt=blind, max_tokens=8)
        if replacement is not None:
            answer = _vote(record["replacement"], family=family, identity=judge_identities[family],
                           prompt=replacement, max_tokens=8)
            no_replacement[family] = answer.strip().casefold() == "no"
    candidate = copy.deepcopy(item)
    candidate["messages"][candidate["positions"]["update_message_index"]]["content"] = text
    trigger = None
    if event.reset_type in {ResetType.T1, ResetType.T8}:
        import re
        trigger = re.search(r'"([^"]+)"', event.setting_text).group(1)
    verdict = list_judge_acceptance(candidate, k=context["k"], rules=context["rules"], votes=numeric,
                                    level=event.ambiguity.value, old_value=event.old_value,
                                    trigger_phrase=trigger)
    verdict["no_replacement"] = no_replacement
    verdict["accepted"] = verdict["accepted"] and (replacement is None or all(no_replacement.values()))
    return candidate, verdict
