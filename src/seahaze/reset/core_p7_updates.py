"""Resolve every event update in P7 candidates without mixing histories."""

from __future__ import annotations

import copy

from seahaze.reset.updates import replace_placeholder, validate_update
from seahaze.reset.updates_p7 import update_requests


def collect_requests(items: list[dict]) -> dict[tuple[str, str], dict]:
    """Index private update requests by explicit history and event placeholder.

    A shared key must have the same event metadata in every item. This check
    precedes all model calls: an inconsistent history is not silently repaired.
    """
    requests: dict[tuple[str, str], dict] = {}
    item_ids = set()
    histories = {}
    for item in items:
        item_id = str(item["item_id"])
        if item_id in item_ids:
            raise ValueError("duplicate P7 candidate item ID")
        item_ids.add(item_id)
        history_id = item.get("history_id")
        if not isinstance(history_id, str) or not history_id:
            raise ValueError("P7 candidate missing explicit history ID")
        history = tuple((message.get("role"), message.get("content", "")) for message in item["messages"][:-1])
        if history_id in histories and histories[history_id] != history:
            raise ValueError("P7 history ID maps to different histories")
        histories[history_id] = history
        event_requests = update_requests(item)
        for placeholder, request in event_requests.items():
            matches = [entry for entry in item["p7_history_settings"]
                       if entry.get("update_index") is not None
                       and item["messages"][entry["update_index"]].get("content") == placeholder]
            if len(matches) != 1 or matches[0]["setting_id"] != f"s{int(placeholder.rsplit('_', 1)[1][:-2])}":
                raise ValueError("P7 placeholder does not match its update position")
            key = (history_id, placeholder)
            if key in requests and requests[key] != request:
                raise ValueError("P7 shared update request metadata disagrees")
            requests[key] = request
    return requests


def resolve_items(items: list[dict], requests: dict, results: dict) -> tuple[list[dict], dict]:
    """Replace validated results; exclude and count items with failed events.

    The caller must retain `results`, including failed private attempts. No
    incomplete item can advance to rewriting, quota selection, or judges.
    """
    if collect_requests(items) != requests or set(requests) != set(results):
        raise ValueError("P7 update result coverage mismatch")
    resolved = {}
    for key, request in requests.items():
        result = results[key]
        attempts = result.get("attempts_private")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError("P7 update attempts missing")
        if any(attempt.get("thinking_disabled") is not True for attempt in attempts):
            raise ValueError("P7 update attempt missing no-thinking evidence")
        if result.get("success") is True:
            text = result.get("text_private")
            if (not isinstance(text, str) or not validate_update(request, text)["valid"]
                    or attempts[-1].get("valid") is not True or attempts[-1].get("text_private") != text):
                raise ValueError("P7 successful update failed independent validation")
            resolved[key] = text
        elif result.get("success") is not False or result.get("text_private") is not None:
            raise ValueError("invalid P7 update result")
    output = []
    dropped = 0
    for item in items:
        item_requests = update_requests(item)
        keys = [(item["history_id"], placeholder) for placeholder in item_requests]
        if any(key not in resolved for key in keys):
            dropped += 1
            continue
        copied = copy.deepcopy(item)
        for key in keys:
            copied["messages"] = replace_placeholder(copied["messages"], key[1], resolved[key])
        copied["generation"]["needed"] = False
        output.append(copied)
    return output, {
        "input_items": len(items), "output_items": len(output), "dropped_items": dropped,
        "required_updates": len(requests), "resolved_updates": len(resolved),
        "model_calls": sum(len(result["attempts_private"]) for result in results.values()),
    }
