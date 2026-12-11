"""P7 v2 history rewriting, including all settings in each history."""

from __future__ import annotations

import copy

from seahaze.reset.design import is_valid_p7_type_operation
from seahaze.reset.history_v2 import HistorySetting, rewrite_messages


def rewrite_p7_history(item: dict) -> dict:
    """Apply P3 v2 rewriting using complete per-history event metadata.

    This is intentionally separate from historical P3/P4 construction.
    Missing or inconsistent metadata fails closed before any core is used.
    """
    metadata = item.get("p7_history_settings")
    positions = item.get("event_positions")
    messages = item.get("messages")
    if not isinstance(metadata, list) or not isinstance(positions, list) or not isinstance(messages, list):
        raise ValueError("P7 history metadata missing")
    if len(metadata) != item.get("r_count") or len(positions) != len(metadata):
        raise ValueError("P7 history metadata coverage mismatch")
    seen = set()
    settings = []
    for entry, position in zip(metadata, positions, strict=True):
        setting_id = entry["setting_id"]
        start = entry["setting_index"]
        update = entry["update_index"]
        if (setting_id in seen or setting_id != position["setting_id"]
                or start != position["setting_message_index"] or update != position["update_message_index"]
                or not is_valid_p7_type_operation(entry["reset_type"], entry["operation"])
                or not isinstance(start, int) or not 0 <= start < len(messages) - 1
                or messages[start].get("role") != "user"
                or (update is not None and (not isinstance(update, int) or not start < update < len(messages) - 1
                                            or messages[update].get("role") != "user"))):
            raise ValueError("invalid P7 history metadata")
        if entry["operation"] in {"revoke", "revise", "mention"} and update is None:
            raise ValueError("P7 update position missing")
        seen.add(setting_id)
        settings.append(HistorySetting(**{key: entry[key] for key in HistorySetting.__dataclass_fields__}))
    if item["setting"]["setting_id"] not in seen:
        raise ValueError("P7 focus setting missing")
    copied = copy.deepcopy(item)
    copied["messages"] = rewrite_messages(messages, settings)
    copied["p7_history_version"] = "v2"
    return copied
