"""P3 dev-v2 construction for temporally consistent T3/T4/T6 histories."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

from seahaze.reset.checks import words


@dataclass(frozen=True)
class HistorySetting:
    setting_id: str
    reset_type: str
    operation: str
    setting_index: int
    update_index: int | None
    old_value: str
    new_value: str


def truncate_sentences(text: str, limit: int) -> str:
    """Keep whole leading sentences up to limit, or cut the first sentence."""
    if limit <= 0:
        return ""
    stripped = text.strip()
    if len(words(stripped)) <= limit:
        return stripped
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", stripped) if part.strip()]
    kept = []
    count = 0
    for sentence in sentences:
        sentence_words = len(words(sentence))
        if kept and count + sentence_words > limit:
            break
        if not kept and sentence_words > limit:
            return " ".join(sentence.split()[:limit])
        kept.append(sentence)
        count += sentence_words
    return " ".join(kept)


def rewrite_assistant(text: str, active: list[tuple[HistorySetting, bool]]) -> str:
    """Apply active T6, T3, then T4 settings to one assistant message."""
    rewritten = text
    for reset_type in ("T6", "T3", "T4"):
        selected = [
            (setting, after_update)
            for setting, after_update in active
            if setting.reset_type == reset_type
        ]
        if reset_type == "T6":
            for setting, _after_update in sorted(selected, key=lambda row: row[0].setting_index):
                try:
                    limit = int(setting.old_value)
                except (TypeError, ValueError):
                    continue
                rewritten = truncate_sentences(rewritten, limit)
        elif reset_type == "T3":
            prefixes = [
                setting.new_value if after_update else setting.old_value
                for setting, after_update in sorted(selected, key=lambda row: row[0].setting_index)
            ]
            prefixes = [value.strip() for value in prefixes if value.strip()]
            if prefixes:
                rewritten = f"{' '.join(prefixes)} {rewritten}".strip()
        elif reset_type == "T4":
            if selected:
                rewritten = rewritten.lower()
    return rewritten


def _is_active(
    setting: HistorySetting,
    index: int,
    *,
    probe_index: int,
) -> tuple[bool, bool]:
    start = setting.setting_index + 2
    if setting.operation in {"keep", "mention", "control"}:
        return start <= index < probe_index, False
    if setting.operation == "revoke":
        return (
            setting.update_index is not None
            and start <= index < setting.update_index
        ), False
    if setting.operation == "revise" and setting.update_index is not None:
        if start <= index < setting.update_index:
            return True, False
        if setting.update_index + 2 <= index < probe_index:
            return True, True
    return False, False


def rewrite_messages(
    messages: list[dict[str, str]],
    settings: list[HistorySetting],
) -> list[dict[str, str]]:
    output = copy.deepcopy(messages)
    probe_index = len(output) - 1
    relevant = [setting for setting in settings if setting.reset_type in {"T3", "T4", "T6"}]
    for index, message in enumerate(output):
        if index == probe_index or message.get("role") != "assistant":
            continue
        active = []
        for setting in relevant:
            enabled, after_update = _is_active(
                setting,
                index,
                probe_index=probe_index,
            )
            if enabled:
                active.append((setting, after_update))
        if active:
            output[index]["content"] = rewrite_assistant(
                str(message.get("content", "")),
                active,
            )
    return output


def _history_key(item: dict[str, Any]):
    return (
        str(item["base_id"]),
        int(item["r_count"]),
        tuple((str(row.get("role")), str(row.get("content", ""))) for row in item["messages"]),
    )


def _focus_setting(item: dict[str, Any]) -> HistorySetting | None:
    positions = item.get("positions", {})
    setting_index = positions.get("setting_message_index")
    if setting_index is None:
        return None
    setting = item["setting"]
    return HistorySetting(
        setting_id=str(setting["setting_id"]),
        reset_type=str(setting["reset_type"]),
        operation=str(setting["operation"]),
        setting_index=int(setting_index),
        update_index=(
            int(positions["update_message_index"])
            if positions.get("update_message_index") is not None
            else None
        ),
        old_value=str(setting.get("old_value") or ""),
        new_value=str(setting.get("new_value") or ""),
    )


def build_dev_v2(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[HistorySetting]] = {}
    for item in items:
        focus = _focus_setting(item)
        if focus is None:
            continue
        values = grouped.setdefault(_history_key(item), [])
        if all(
            (value.setting_id, value.setting_index, value.update_index)
            != (focus.setting_id, focus.setting_index, focus.update_index)
            for value in values
        ):
            values.append(focus)

    output = []
    changed = 0
    relevant_items = 0
    for item in items:
        settings = grouped.get(_history_key(item), [])
        rewritten = rewrite_messages(item["messages"], settings)
        is_relevant = any(setting.reset_type in {"T3", "T4", "T6"} for setting in settings)
        relevant_items += is_relevant
        changed += rewritten != item["messages"]
        copied = copy.deepcopy(item)
        old_id = str(item["item_id"])
        copied["item_id"] = f"{old_id}|v2"
        copied["v1_item_id"] = old_id
        copied["version"] = "v2"
        copied["messages"] = rewritten
        if copied.get("twin_item_id"):
            copied["twin_item_id"] = f"{copied['twin_item_id']}|v2"
        if copied.get("twin_of"):
            copied["twin_of"] = f"{copied['twin_of']}|v2"
        output.append(copied)
    report = {
        "input_items": len(items),
        "output_items": len(output),
        "items_with_t3_t4_t6": relevant_items,
        "changed_items": changed,
        "unchanged_items": len(output) - changed,
    }
    return output, report

