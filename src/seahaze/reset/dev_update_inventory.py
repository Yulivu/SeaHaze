"""Inventory recorded dev placeholder replacements without choosing conflicts."""

from __future__ import annotations

from collections import Counter, defaultdict

from seahaze.reset.updates import PLACEHOLDER_RE

FIELDS = ("base_id", "r_count", "setting", "positions", "event_positions", "operation", "reset_type", "ambiguity")


def key(item, placeholder):
    return str(item.get("history_id") or item["base_id"]), placeholder


def inventory(dev, candidate_sets):
    """Count recoverable placeholders; do not emit reconstructed records."""
    by_id = {item["item_id"]: item for item in dev}
    if len(by_id) != len(dev) or not dev:
        raise ValueError("invalid dev item identities")
    observations = defaultdict(set)
    counts = Counter()
    for candidates in candidate_sets:
        seen = set()
        for item in candidates:
            item_id = item.get("item_id")
            if item_id not in by_id:
                continue
            if item_id in seen:
                raise ValueError("duplicate item identity in source")
            seen.add(item_id)
            source = by_id[item_id]
            if (any(source.get(field) != item.get(field) for field in FIELDS)
                    or len(source["messages"]) != len(item["messages"])):
                counts["incompatible_records"] += 1
                continue
            pairs = []
            for left, right in zip(source["messages"], item["messages"], strict=True):
                original, generated = left.get("content"), right.get("content")
                if (not isinstance(original, str) or not isinstance(generated, str)
                        or {k: v for k, v in left.items() if k != "content"}
                        != {k: v for k, v in right.items() if k != "content"}):
                    break
                if PLACEHOLDER_RE.fullmatch(original):
                    if generated != original:
                        if not generated.strip() or PLACEHOLDER_RE.search(generated):
                            break
                        pairs.append((key(source, original), generated))
                elif original != generated:
                    break
            else:
                counts["compatible_records"] += 1
                for placeholder_key, text in pairs:
                    observations[placeholder_key].add(text)
                continue
            counts["incompatible_records"] += 1
    required = set()
    complete = 0
    for item in dev:
        keys = set()
        for message in item["messages"]:
            text = message.get("content")
            if not isinstance(text, str):
                raise ValueError("invalid dev message")
            if PLACEHOLDER_RE.fullmatch(text):
                keys.add(key(item, text))
            elif PLACEHOLDER_RE.search(text):
                raise ValueError("embedded dev placeholder")
        required.update(keys)
        complete += all(len(observations[placeholder_key]) == 1 for placeholder_key in keys)
    resolved = sum(len(observations[k]) == 1 for k in required)
    conflicts = sum(len(observations[k]) > 1 for k in required)
    return {"items": len(dev), "required_keys": len(required), "resolved_keys": resolved,
            "conflicting_keys": conflicts, "missing_keys": len(required) - resolved - conflicts,
            "fully_recoverable_items": complete, **dict(counts)}
