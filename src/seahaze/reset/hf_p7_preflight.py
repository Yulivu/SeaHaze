"""Fail-closed validation of saved P7 D-1 positions against rendered histories."""

from __future__ import annotations


def validate_detection_spans(prepared, entries):
    messages = prepared["messages"]
    spans = prepared["message_token_spans"]
    if len(messages) != len(spans) or not isinstance(entries, list):
        raise ValueError("detection_structure")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("detection_structure")
        target, update, action = entry.get("target_index"), entry.get("update_index"), entry.get("auto_span")
        if (not isinstance(target, int) or isinstance(target, bool)
                or not isinstance(update, int) or isinstance(update, bool)
                or not 0 <= target < update < len(messages) - 1):
            raise ValueError("detection_indices")
        if messages[target].get("role") != "user" or messages[update].get("role") != "user":
            raise ValueError("detection_roles")
        if (not isinstance(action, (list, tuple)) or len(action) != 2
                or any(not isinstance(i, int) or isinstance(i, bool) for i in action)):
            raise ValueError("detection_action")
        start, end = spans[target]
        if not start <= action[0] < action[1] <= end:
            raise ValueError("detection_span_outside_target")
