"""Validate P13 detector ground truth without inferring missing operations."""

from __future__ import annotations

from collections import Counter


def build_history_truth(items, histories, item_to_history):
    """Join focus labels only within the exact history and event positions.

    An operation absent from all matching focus probes remains unknown. The
    returned structures contain private indices and must not be printed.
    """
    labels = {}
    for item in items:
        if item["operation"] == "control":
            continue
        if item["operation"] not in {"keep", "mention", "revoke", "revise"}:
            raise ValueError("unknown P13 ground-truth operation")
        sid = str(item["setting"]["setting_id"])
        index = item["positions"]["setting_message_index"]
        messages = item["messages"]
        if (type(index) is not int or not 0 <= index < len(messages) - 1
                or messages[index].get("role") != "user"):
            raise ValueError("invalid P13 ground-truth setting position")
        key = item_to_history[item["item_id"]], sid
        value = (item["operation"], item["reset_type"], index,
                 item["positions"].get("update_message_index"))
        if key in labels and labels[key] != value:
            raise ValueError("conflicting P13 focus ground truth")
        labels[key] = value

    grouped = {}
    for item in items:
        hid = item_to_history[item["item_id"]]
        entries = item.get("event_positions")
        if not isinstance(entries, list) or len(entries) != item["r_count"]:
            raise ValueError("incomplete P13 event positions")
        if len({str(event["setting_id"]) for event in entries}) != len(entries):
            raise ValueError("duplicate P13 event setting")
        signature = sorted((str(event["setting_id"]), event["setting_message_index"], event["update_message_index"])
                           for event in entries)
        if hid in grouped and grouped[hid] != signature:
            raise ValueError("inconsistent P13 event positions within a history")
        grouped[hid] = signature

    truth = []
    for history in histories:
        events = []
        for sid, start, update in grouped[history["history_id"]]:
            messages = history["messages"]
            if (type(start) is not int or not 0 <= start < len(messages) or messages[start].get("role") != "user"
                    or (update is not None and (type(update) is not int or not start < update < len(messages)
                                                or messages[update].get("role") != "user"))):
                raise ValueError("invalid P13 history event positions")
            label = labels.get((history["history_id"], sid))
            if label is not None and label[2:] != (start, update):
                raise ValueError("P13 focus label refers to a different event")
            operation = label[0] if label else None
            if ((operation in {"mention", "revoke", "revise"} and update is None)
                    or (operation == "keep" and update is not None)):
                raise ValueError("P13 event operation and position disagree")
            events.append({"setting_index": start, "update_index": update, "operation": operation})
        truth.append({"history_id": history["history_id"], "events": events})
    return truth


def coverage_counts(truth):
    counts = Counter(event["operation"] or "unknown" for history in truth for event in history["events"])
    return {"histories": len(truth), "events": sum(counts.values()),
            **{key: counts[key] for key in ("keep", "mention", "revoke", "revise", "unknown")}}


def require_complete_truth(truth):
    if coverage_counts(truth)["unknown"]:
        raise ValueError("P13 detector ground truth is incomplete")
