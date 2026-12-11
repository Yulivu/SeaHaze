"""Count legacy placeholder locations without exposing private text or IDs."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

_SLOT = re.compile(
    r"\[\[GENERATE_[^\]\n]*\]\]|\{\{[^{}\n]+\}\}|"
    r"\{[A-Za-z_][A-Za-z0-9_. -]*\}|<[A-Za-z_][A-Za-z0-9_. -]*>"
)


def contains_slot(text):
    return bool(_SLOT.search(text))


def _history(row):
    messages = row.get("messages")
    probe = row.get("positions", {}).get("probe_message_index")
    if (not isinstance(messages, list) or not messages or type(probe) is not int
            or probe != len(messages) - 1):
        raise ValueError("legacy row missing final probe position")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("legacy row contains invalid messages")
    return messages[:-1]


def _history_key(messages):
    # Only a digest is kept between passes; no historical text is printed.
    data = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).digest()


def _record_operations(row, operations):
    positions = row.get("positions", {})
    update = positions.get("update_message_index")
    operation = row.get("operation")
    if type(update) is int and operation in {"revise", "revoke", "mention"}:
        operations[update].add(operation)
    for event in row.get("p7_history_settings", []):
        update, operation = event.get("update_index"), event.get("operation")
        if type(update) is int and operation in {"revise", "revoke", "mention"}:
            operations[update].add(operation)


def summarize(read_rows):
    """Two-pass per-item counts; an unknown/conflicting event is never guessed.

    `read_rows` must return a fresh iterable for each pass. Categories may
    overlap; the total is the union over all history messages, not a sum.
    """
    by_history = defaultdict(lambda: defaultdict(set))
    for row in read_rows():
        history = _history(row)
        _record_operations(row, by_history[_history_key(history)])
    counts = Counter()
    for row in read_rows():
        history = _history(row)
        operations = by_history[_history_key(history)]
        settings, updates = set(), set()
        for event in row.get("event_positions", []):
            setting, update = event.get("setting_message_index"), event.get("update_message_index")
            if type(setting) is int:
                settings.add(setting)
            if type(update) is int:
                updates.add(update)
        positions = row.get("positions", {})
        if type(positions.get("setting_message_index")) is int:
            settings.add(positions["setting_message_index"])
        if type(positions.get("update_message_index")) is int:
            updates.add(positions["update_message_index"])
        categories = set()
        for i, message in enumerate(history):
            if not contains_slot(message["content"]):
                continue
            if i in settings:
                categories.add("setting")
            if i in updates:
                known = operations.get(i, set())
                if known == {"mention"}:
                    categories.add("mention")
                elif known and known <= {"revoke", "revise"}:
                    categories.add("update")
                else:
                    categories.add("update_or_mention_unknown")
            if i not in settings and i not in updates:
                categories.add("other_history")
        counts["items"] += 1
        if categories:
            counts["any_history"] += 1
        counts.update(categories)
    return {key: counts[key] for key in (
        "items", "any_history", "setting", "update", "mention", "other_history",
        "update_or_mention_unknown",
    )}
