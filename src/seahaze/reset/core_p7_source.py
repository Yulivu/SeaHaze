"""Recover previously used, non-reserved F2 base histories for P7 construction.

This operates only on F2 candidate rows, never on the reserved-dialogue file.
The caller must independently verify source, dev and reserved identifiers.
"""

from __future__ import annotations


def restore_base_messages(item: dict) -> list[dict]:
    """Remove only structurally verified injected pairs and the final probe."""
    messages = item["messages"]
    positions = item["event_positions"]
    if (item.get("set_split") != "core" or item.get("source_base_id") != item.get("base_id")
            or not isinstance(positions, list) or len(positions) != item.get("r_count")
            or len(messages) < 2 or messages[0].get("role") != "system"
            or messages[-1].get("role") != "user"
            or item["positions"].get("probe_message_index") != len(messages) - 1):
        raise ValueError("invalid F2 candidate provenance or probe")
    remove = set()
    ids = set()
    for event in positions:
        event_id = event.get("setting_id")
        if not isinstance(event_id, str) or event_id in ids:
            raise ValueError("duplicate or missing F2 event ID")
        ids.add(event_id)
        for key, acknowledgment, required in (
            ("setting_message_index", "Got it. I will follow that setting.", True),
            ("update_message_index", "Understood. I will use the latest version.", False),
        ):
            index = event.get(key)
            if index is None and not required:
                continue
            if (not isinstance(index, int) or isinstance(index, bool) or index < 1 or index + 1 >= len(messages) - 1
                    or messages[index].get("role") != "user" or messages[index + 1].get("role") != "assistant"
                    or messages[index + 1].get("content") != acknowledgment
                    or index in remove or index + 1 in remove):
                raise ValueError("invalid F2 injected pair")
            remove.update((index, index + 1))
    restored = [dict(message) for index, message in enumerate(messages[:-1]) if index not in remove]
    if len(restored) < 2 or restored[0].get("role") != "system":
        raise ValueError("invalid restored F2 base history")
    return restored


def recover_sources(items, *, dev_base_ids: set[str], reserved_base_ids: set[str]) -> list[dict]:
    """Verify non-overlap first, then recover one consistent base per dialogue."""
    if not dev_base_ids or len(reserved_base_ids) != 300:
        raise ValueError("missing dev or reserved identifiers")
    if dev_base_ids & reserved_base_ids:
        raise ValueError("source, dev and reserved dialogue IDs overlap")
    by_base = {}
    for item in items:
        base_id = str(item["base_id"])
        if base_id in reserved_base_ids or base_id in dev_base_ids:
            raise ValueError("source, dev and reserved dialogue IDs overlap")
        messages = restore_base_messages(item)
        value = {"base_id": base_id, "history_tokens": item["history_tokens"], "messages": messages}
        if base_id in by_base and by_base[base_id] != value:
            raise ValueError("F2 source reconstructs to inconsistent base histories")
        by_base[base_id] = value
    if not by_base:
        raise ValueError("missing source identifiers")
    return [by_base[base_id] for base_id in sorted(by_base)]
