"""Recover recorded P13 event labels only from exactly replayed dev histories."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict

from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.updates import PLACEHOLDER_RE


def _history(item):
    return str(item["base_id"]), tuple((row["role"], row.get("content", "")) for row in item["messages"][:-1])


def _generation_key(item):
    return str(item.get("history_id") or item["base_id"])


def recorded_source_items(original, dev_v1, dev_v2):
    """Replay saved source records; never infer an unrecorded event label.

    Original placeholder replacements are recovered only from matching saved
    dev-v1 records. Conflicting replacements remain unknown. Additional focus
    labels are admitted only when every source message and every event position
    exactly match the corresponding dev-v1 history after that replay.
    """
    original, dev_v1, dev_v2 = list(original), list(dev_v1), list(dev_v2)
    by_id = {str(item["item_id"]): item for item in original}
    v1_by_id = {str(item["item_id"]): item for item in dev_v1}
    if (not original or len(by_id) != len(original) or len(v1_by_id) != len(dev_v1)
            or len(dev_v1) != len(dev_v2) or not set(v1_by_id).issubset(by_id)):
        raise ValueError("incomplete original dev source")
    replay, _ = build_dev_v2(dev_v1)
    replay_by_id = {item["v1_item_id"]: item for item in replay}
    if (len(replay_by_id) != len(dev_v1) or {item.get("v1_item_id") for item in dev_v2} != set(v1_by_id)
            or any(replay_by_id[item["v1_item_id"]] != item for item in dev_v2)):
        raise ValueError("dev v2 is not an exact replay of v1")

    replacements = defaultdict(set)
    for item in dev_v1:
        source = by_id[item["item_id"]]
        for field in ("base_id", "r_count", "setting", "positions", "event_positions", "operation", "reset_type"):
            if source.get(field) != item.get(field):
                raise ValueError("saved dev source metadata mismatch")
        if len(source["messages"]) != len(item["messages"]):
            raise ValueError("saved dev source message count mismatch")
        for raw, saved in zip(source["messages"], item["messages"], strict=True):
            if raw.get("role") != saved.get("role"):
                raise ValueError("saved dev source role mismatch")
            raw_text, saved_text = raw.get("content"), saved.get("content")
            if not isinstance(raw_text, str) or not isinstance(saved_text, str):
                raise ValueError("saved dev source message missing")
            if PLACEHOLDER_RE.fullmatch(raw_text):
                if not saved_text or PLACEHOLDER_RE.search(saved_text):
                    raise ValueError("saved dev source update unresolved")
                replacements[_generation_key(source), raw_text].add(saved_text)
            elif raw_text != saved_text:
                raise ValueError("saved dev source text mismatch")
    conflicts = {key for key, values in replacements.items() if len(values) != 1}
    targets = defaultdict(list)
    for v2 in dev_v2:
        v1 = v1_by_id[v2["v1_item_id"]]
        targets[_history(v1)].append(v2)

    extras, counts = [], Counter()
    dev_ids = {item["item_id"] for item in dev_v2}
    for source in original:
        resolved = copy.deepcopy(source)
        for row in resolved["messages"]:
            text = row.get("content")
            if not isinstance(text, str):
                raise ValueError("original dev source message missing")
            if PLACEHOLDER_RE.fullmatch(text):
                values = replacements.get((_generation_key(source), text), set())
                if len(values) != 1:
                    counts["unresolved_source_items"] += 1
                    break
                row["content"] = next(iter(values))
            elif PLACEHOLDER_RE.search(text):
                raise ValueError("embedded dev source placeholder")
        else:
            matching = targets.get(_history(resolved), [])
            if not matching:
                continue
            counts["exact_v1_history_source_items"] += 1
            for target in matching:
                if resolved.get("event_positions") != target.get("event_positions"):
                    raise ValueError("dev source event positions differ")
                setting = resolved.get("setting", {})
                if (resolved.get("operation") != setting.get("operation")
                        or resolved.get("reset_type") != setting.get("reset_type")):
                    raise ValueError("dev source focus metadata conflict")
                extra = copy.deepcopy(resolved)
                synthetic_id = f"p13-recorded-source-{len(extras):06d}"
                if synthetic_id in dev_ids:
                    raise ValueError("dev source synthetic ID collision")
                extra["item_id"] = synthetic_id
                extra["messages"] = copy.deepcopy(target["messages"][:-1]) + [copy.deepcopy(resolved["messages"][-1])]
                extras.append(extra)
    return list(dev_v2) + extras, {"original_items": len(original), "dev_items": len(dev_v1),
                                   "placeholder_keys": len(replacements), "placeholder_conflicts": len(conflicts),
                                   "exact_v1_history_source_items": counts["exact_v1_history_source_items"],
                                   "unresolved_source_items": counts["unresolved_source_items"],
                                   "extra_recorded_labels": len(extras)}
