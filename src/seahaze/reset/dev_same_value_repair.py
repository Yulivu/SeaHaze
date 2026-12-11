"""Prepare distinct-value replacement requests without rewriting histories."""

from __future__ import annotations

import hashlib
import json

from seahaze.reset.checks import norm
from seahaze.reset.update_representatives import focus_representatives


def _alternatives(setting, table):
    kind = setting.get("reset_type")
    entries = table.get(kind)
    if not isinstance(entries, list):
        raise ValueError("same-value phrase source is missing")
    if kind in {"T2", "T3", "T5", "T7"}:
        if any(not isinstance(entry, str) for entry in entries):
            raise ValueError("same-value phrase source has invalid entries")
        values = entries
    elif kind == "T8":
        probe = setting.get("probe")
        if not isinstance(probe, str) or not probe.endswith("?"):
            raise ValueError("same-value T8 target is missing")
        if any(not isinstance(entry, dict) or not isinstance(entry.get("question"), str)
               or not isinstance(entry.get("value"), str) for entry in entries):
            raise ValueError("same-value T8 phrase source has invalid entries")
        values = [entry["value"] for entry in entries if entry["question"] == probe.removesuffix("?")]
    else:
        raise ValueError("same-value event type is unsupported")
    old = norm(str(setting.get("old_value") or ""))
    candidates = sorted({value.strip() for value in values if value.strip() and norm(value.strip())
                         and old not in norm(value.strip()) and norm(value.strip()) not in old})
    if not old or not candidates:
        raise ValueError("same-value revision has no non-overlapping alternative")
    return candidates


def prepare_same_value_requests(prepared, original, table, *, expected):
    """Create unjudged requests; don't modify records or accept replacement values."""
    keys = prepared.get("same_value_keys_private")
    if (not isinstance(keys, list) or len(keys) != expected
            or any(not isinstance(key, list) or len(key) != 2 or any(not isinstance(x, str) for x in key)
                   for key in keys) or len({tuple(key) for key in keys}) != len(keys)):
        raise ValueError("same-value repair key coverage mismatch")
    representatives = focus_representatives(original)
    requests = []
    for key in sorted(keys):
        if tuple(key) not in representatives:
            raise ValueError("same-value focus representative missing")
        source = representatives[tuple(key)]["item"]
        setting = source["setting"]
        old = norm(str(setting.get("old_value") or ""))
        if (setting.get("operation") != "revise" or not old
                or norm(str(setting.get("new_value") or "")) != old):
            raise ValueError("same-value focus metadata mismatch")
        options = _alternatives(setting, table)
        payload = json.dumps(["dev-same-value-repair-v1", key], ensure_ascii=False, separators=(",", ":")).encode()
        choice = int.from_bytes(hashlib.sha256(payload).digest(), "big") % len(options)
        revised = {**setting, "new_value": options[choice]}
        requests.append({"request_id": f"same-repair-{len(requests):06d}", "key_private": key,
                         "item_private": {"setting": revised}})
    return {"requests_private": requests, "updates_generated": 0, "histories_rebuilt": 0,
            "judges_complete": False, "eligible_for_merge": False}
