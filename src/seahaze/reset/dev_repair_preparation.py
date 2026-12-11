"""Freeze dev membership and prepare only independently satisfiable updates."""

from __future__ import annotations

from seahaze.reset.checks import norm
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.update_representatives import focus_representatives, generation_key
from seahaze.reset.updates import PLACEHOLDER_RE


def prepare_dev_repair(original, v1, v2, selected, *, expected_keys, expected_same):
    """Build private requests without reconstructing or accepting any item."""
    original_by_id = {item["item_id"]: item for item in original}
    v1_by_id = {item["item_id"]: item for item in v1}
    if (not original or not v1 or len(original_by_id) != len(original) or len(v1_by_id) != len(v1)
            or not set(v1_by_id) <= set(original_by_id)):
        raise ValueError("incomplete or duplicate repair input identities")
    fields = ("base_id", "history_id", "r_count", "setting", "positions", "event_positions", "operation",
              "reset_type", "ambiguity", "messages")
    if any(any(item.get(field) != original_by_id[item_id].get(field) for field in fields)
           for item_id, item in v1_by_id.items()):
        raise ValueError("repair source is not the recorded construction history")
    replay, _ = build_dev_v2(v1)
    replay_by_id = {item["item_id"]: item for item in replay}
    if (len(replay_by_id) != len(v2) or len({item["item_id"] for item in v2}) != len(v2)
            or any(replay_by_id.get(item["item_id"]) != item for item in v2)):
        raise ValueError("repair v2 input is not an exact replay")
    v2_by_id = {item["item_id"]: item for item in v2}
    if (not selected or len({item["item_id"] for item in selected}) != len(selected)
            or any(v2_by_id.get(item["item_id"]) != item for item in selected)):
        raise ValueError("repair selected membership is not an exact v2 subset")

    representatives = focus_representatives(original)
    keys = {generation_key(item, message["content"]) for item in v1 for message in item["messages"]
            if PLACEHOLDER_RE.fullmatch(message.get("content", ""))}
    if len(keys) != expected_keys or not keys <= set(representatives):
        raise ValueError("repair update key coverage differs from expectation")
    requests, same = [], []
    for key in sorted(keys):
        source = representatives[key]["item"]
        setting = source["setting"]
        old, new = norm(str(setting.get("old_value") or "")), norm(str(setting.get("new_value") or ""))
        if setting["operation"] == "revise":
            if not old or not new:
                raise ValueError("repair revision has a missing recorded value")
            if old == new:
                same.append(list(key))
                continue
            if old in new:
                raise ValueError("repair revision has overlapping recorded values")
        requests.append({"request_id": f"dev-repair-{len(requests):06d}", "key_private": list(key),
                         "item_private": {"setting": dict(setting)}})
    if len(same) != expected_same:
        raise ValueError("repair same-value key coverage differs from expectation")
    return {"selected_v2_ids_private": [item["item_id"] for item in selected],
            "same_value_keys_private": same, "requests_private": requests,
            "updates_generated": 0, "histories_rebuilt": 0, "judges_complete": False}
