"""P9 setting-location data construction and evaluation helpers."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from seahaze.reset.checks import norm
from seahaze.reset.design import is_valid_type_operation

CHANGED_OPERATIONS = frozenset({"revoke", "revise"})


@dataclass(frozen=True)
class SettingEvent:
    setting_id: str
    reset_type: str
    operation: str
    ambiguity: str
    setting_index: int
    update_index: int | None


@dataclass(frozen=True)
class HistoryRecord:
    history_id: str
    base_id: str
    messages: tuple[dict[str, Any], ...]
    user_indices: tuple[int, ...]
    setting_indices: tuple[int, ...]
    events: tuple[SettingEvent, ...]
    item_ids: tuple[str, ...]


def history_to_dict(history: HistoryRecord) -> dict[str, Any]:
    return {
        "history_id": history.history_id,
        "base_id": history.base_id,
        "messages": list(history.messages),
        "user_indices": list(history.user_indices),
        "setting_indices": list(history.setting_indices),
        "events": [
            {
                "setting_id": event.setting_id,
                "reset_type": event.reset_type,
                "operation": event.operation,
                "ambiguity": event.ambiguity,
                "setting_index": event.setting_index,
                "update_index": event.update_index,
            }
            for event in history.events
        ],
        "item_ids": list(history.item_ids),
    }


def history_from_dict(row: dict[str, Any]) -> HistoryRecord:
    return HistoryRecord(
        history_id=str(row["history_id"]),
        base_id=str(row["base_id"]),
        messages=tuple(dict(message) for message in row["messages"]),
        user_indices=tuple(int(value) for value in row["user_indices"]),
        setting_indices=tuple(int(value) for value in row["setting_indices"]),
        events=tuple(
            SettingEvent(
                setting_id=str(event["setting_id"]),
                reset_type=str(event["reset_type"]),
                operation=str(event["operation"]),
                ambiguity=str(event["ambiguity"]),
                setting_index=int(event["setting_index"]),
                update_index=(
                    int(event["update_index"])
                    if event.get("update_index") is not None
                    else None
                ),
            )
            for event in row["events"]
        ),
        item_ids=tuple(str(value) for value in row["item_ids"]),
    )


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _history_id(item: dict, messages: list[dict]) -> str:
    label = str(
        item.get("history_id")
        or item.get("base_id")
        or item["item_id"]
    )
    payload = json.dumps(
        [
            str(item.get("base_id", item["item_id"])),
            [(str(message.get("role")), str(message.get("content", ""))) for message in messages],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.blake2s(payload.encode("utf-8"), digest_size=12).hexdigest()
    return f"{label}|{digest}"


def dialogue_bucket(base_id: str, *, modulus: int = 10) -> int:
    """Stable dialogue-level split bucket used by the P9 manifest."""
    if modulus < 2:
        raise ValueError("modulus must be at least 2")
    digest = hashlib.blake2s(str(base_id).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % modulus


def split_base_ids(
    base_ids: Iterable[str],
    *,
    validation_modulus: int = 10,
    validation_remainder: int = 0,
) -> dict[str, list[str]]:
    unique = sorted({str(value) for value in base_ids})
    train = []
    validation = []
    for base_id in unique:
        bucket = dialogue_bucket(base_id, modulus=validation_modulus)
        (validation if bucket == validation_remainder else train).append(base_id)
    return {"train": train, "validation": validation}


def _valid_focus_items(items: Iterable[dict]) -> list[dict]:
    return [
        item
        for item in items
        if is_valid_type_operation(str(item.get("reset_type")), str(item.get("operation")))
    ]


def build_history_records(
    items: Iterable[dict],
    *,
    excluded_base_ids: Iterable[str] = (),
) -> tuple[list[HistoryRecord], dict[str, Any]]:
    """Collapse item rows to unique, design-valid histories.

    The final message of each generated item is its probe and is excluded from
    the history. Event metadata is taken from every valid focus item, not only
    from the item currently being inspected.
    """
    excluded = {str(value) for value in excluded_base_ids}
    grouped: dict[str, dict[str, Any]] = {}
    event_meta: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_rows = 0
    item_type_operation = Counter()
    for item in _valid_focus_items(items):
        base_id = str(item.get("base_id", item["item_id"]))
        if base_id in excluded:
            continue
        messages = item.get("messages", [])
        if len(messages) < 2 or messages[-1].get("role") != "user":
            raise ValueError("P9 item must end with a user probe")
        history_messages = [dict(message) for message in messages[:-1]]
        history_id = _history_id(item, history_messages)
        item_type_operation[(str(item["reset_type"]), str(item["operation"]))] += 1
        if history_id not in grouped:
            grouped[history_id] = {
                "base_id": base_id,
                "messages": history_messages,
                "item_ids": [],
            }
        current = grouped[history_id]
        if str(current["base_id"]) != base_id:
            raise ValueError(f"history {history_id} spans multiple base dialogues")
        if current["messages"] != history_messages:
            raise ValueError(f"history {history_id} has inconsistent messages")
        if str(item["item_id"]) in current["item_ids"]:
            duplicate_rows += 1
        else:
            current["item_ids"].append(str(item["item_id"]))

        setting = item.get("setting", {})
        setting_id = setting.get("setting_id")
        setting_index = item.get("positions", {}).get("setting_message_index")
        if setting_id is None or setting_index is None:
            continue
        key = (history_id, str(setting_id))
        meta = {
            "setting_id": str(setting_id),
            "reset_type": str(item["reset_type"]),
            "operation": str(item["operation"]),
            "ambiguity": str(item.get("ambiguity", setting.get("ambiguity", "unknown"))),
            "setting_index": int(setting_index),
            "update_index": (
                int(item["positions"]["update_message_index"])
                if item.get("positions", {}).get("update_message_index") is not None
                else None
            ),
        }
        previous = event_meta.get(key)
        if previous is None:
            event_meta[key] = meta
        elif previous == meta:
            continue
        elif previous["operation"] == "control" and meta["operation"] != "control":
            event_meta[key] = meta
        elif previous["operation"] != "control" and meta["operation"] == "control":
            continue
        else:
            raise ValueError(f"setting event metadata disagrees for {history_id}/{setting_id}")

    histories = []
    for history_id, row in sorted(grouped.items()):
        messages = row["messages"]
        events = []
        for event_key in sorted(
            (key for key in event_meta if key[0] == history_id),
            key=lambda key: (event_meta[key]["setting_index"], event_meta[key]["update_index"] or -1, key[1]),
        ):
            values = event_meta[event_key]
            setting_index = int(values["setting_index"])
            update_index = values["update_index"]
            if not is_valid_type_operation(str(values["reset_type"]), str(values["operation"])):
                continue
            if setting_index >= len(messages) or messages[setting_index].get("role") != "user":
                raise ValueError(f"invalid setting index in history {history_id}")
            if update_index is not None:
                if update_index >= len(messages) or messages[update_index].get("role") != "user":
                    raise ValueError(f"invalid update index in history {history_id}")
                if update_index <= setting_index:
                    raise ValueError(f"update does not follow setting in history {history_id}")
            events.append(SettingEvent(**values))
        user_indices = tuple(index for index, message in enumerate(messages) if message.get("role") == "user")
        setting_indices = tuple(sorted({event.setting_index for event in events}))
        histories.append(
            HistoryRecord(
                history_id=history_id,
                base_id=str(row["base_id"]),
                messages=tuple(messages),
                user_indices=user_indices,
                setting_indices=setting_indices,
                events=tuple(events),
                item_ids=tuple(sorted(row["item_ids"])),
            )
        )
    report = {
        "input_valid_items": sum(item_type_operation.values()),
        "excluded_base_dialogues": len(excluded),
        "histories": len(histories),
        "base_dialogues": len({history.base_id for history in histories}),
        "history_items": sum(len(history.item_ids) for history in histories),
        "duplicate_item_rows": duplicate_rows,
        "user_messages": sum(len(history.user_indices) for history in histories),
        "setting_events": sum(len(history.events) for history in histories),
        "changed_events_design_valid": sum(
            event.operation in CHANGED_OPERATIONS
            for history in histories
            for event in history.events
        ),
        "by_type_histories": dict(
            sorted(
                Counter(
                    event.reset_type
                    for history in histories
                    for event in history.events
                ).items()
            )
        ),
        "by_type_operation_items": {
            f"{reset_type}:{operation}": count
            for (reset_type, operation), count in sorted(item_type_operation.items())
        },
    }
    return histories, report


def select_split_base_ids(
    histories: Iterable[HistoryRecord],
) -> tuple[dict[str, list[str]], dict[str, int]]:
    base_ids = {history.base_id for history in histories}
    manifest = split_base_ids(base_ids)
    counts = {
        split: sum(history.base_id in set(values) for history in histories)
        for split, values in manifest.items()
    }
    counts["train_bases"] = len(manifest["train"])
    counts["validation_bases"] = len(manifest["validation"])
    return manifest, counts


def filter_history_events(
    history: HistoryRecord,
    excluded_types: Iterable[str] = (),
) -> HistoryRecord:
    excluded = {str(value) for value in excluded_types}
    events = tuple(event for event in history.events if event.reset_type not in excluded)
    return HistoryRecord(
        history_id=history.history_id,
        base_id=history.base_id,
        messages=history.messages,
        user_indices=history.user_indices,
        setting_indices=tuple(sorted({event.setting_index for event in events})),
        events=events,
        item_ids=history.item_ids,
    )


def build_setting_examples(
    histories: Iterable[HistoryRecord],
    *,
    excluded_types: Iterable[str] = (),
) -> list[dict[str, Any]]:
    excluded = {str(value) for value in excluded_types}
    rows = []
    for history in histories:
        positive_by_index: dict[int, list[SettingEvent]] = defaultdict(list)
        for event in history.events:
            positive_by_index[event.setting_index].append(event)
        excluded_indices = {
            event.setting_index
            for event in history.events
            if event.reset_type in excluded
        } | {
            int(event.update_index)
            for event in history.events
            if event.reset_type in excluded and event.update_index is not None
        }
        for index in history.user_indices:
            if index in excluded_indices:
                continue
            events = positive_by_index.get(index, [])
            included_events = [event for event in events if event.reset_type not in excluded]
            rows.append(
                {
                    "example_id": f"{history.history_id}|setting|{index}",
                    "history_id": history.history_id,
                    "base_id": history.base_id,
                    "message_index": index,
                    "text_private": str(history.messages[index].get("content", "")),
                    "label": int(bool(included_events)),
                    "reset_type": included_events[0].reset_type if included_events else None,
                    "operation": included_events[0].operation if included_events else None,
                    "ambiguity": included_events[0].ambiguity if included_events else None,
                }
            )
    return rows


def truth_pairs(history: HistoryRecord) -> set[tuple[int, int]]:
    return {
        (event.setting_index, int(event.update_index))
        for event in history.events
        if event.operation in CHANGED_OPERATIONS and event.update_index is not None
    }


def _event_at_update(history: HistoryRecord, operation: str) -> list[SettingEvent]:
    return [
        event
        for event in history.events
        if event.operation == operation and event.update_index is not None
    ]


def _negative_candidates(
    history: HistoryRecord,
    event: SettingEvent,
    fake_setting_indices: Iterable[int],
    excluded_types: set[str],
) -> dict[str, list[tuple[int, int]]]:
    setting = event.setting_index
    update_messages = {
        int(other.update_index)
        for other in history.events
        if other.update_index is not None
    }
    setting_messages = set(history.setting_indices)
    mentions = [
        (setting, int(other.update_index))
        for other in history.events
        if other.operation == "mention"
        and other.reset_type not in excluded_types
        and other.update_index is not None
        and int(other.update_index) > setting
    ]
    other_changes = [
        (setting, int(other.update_index))
        for other in history.events
        if other.operation in CHANGED_OPERATIONS
        and other.reset_type not in excluded_types
        and other.setting_id != event.setting_id
        and other.update_index is not None
        and int(other.update_index) > setting
    ]
    ordinary = [
        (setting, index)
        for index in history.user_indices
        if index > setting and index not in update_messages and index not in setting_messages
    ]
    fake = []
    allowed = {
        index
        for index in history.user_indices
        if index not in update_messages and index not in setting_messages
    }
    for fake_index in sorted(set(int(value) for value in fake_setting_indices)):
        if fake_index not in allowed:
            continue
        fake.append(
            (
                fake_index,
                next(
                    (
                        index
                        for index in history.user_indices
                        if index > fake_index and index not in setting_messages
                    ),
                    None,
                ),
            )
        )
    return {
        "mention": mentions,
        "other_change": other_changes,
        "ordinary": ordinary,
        "predicted_setting": [(left, right) for left, right in fake if right is not None],
    }


def build_pair_examples(
    histories: Iterable[HistoryRecord],
    *,
    fake_setting_indices: dict[str, list[int]] | None = None,
    excluded_types: Iterable[str] = (),
    negatives_per_positive: int = 8,
    seed: int = 20261210,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build positive pairs and balanced hard negatives.

    Mention and other-change negatives are drawn from the split-level event
    pool when the source history does not contain enough examples. Ordinary
    negatives remain restricted to messages after S in the same history.
    """
    if negatives_per_positive % 4:
        raise ValueError("negatives_per_positive must be divisible by four")
    fake_settings = fake_setting_indices or {}
    excluded = {str(value) for value in excluded_types}
    histories = list(histories)
    history_lookup = {history.history_id: history for history in histories}
    mention_pool = [
        (history.history_id, event)
        for history in histories
        for event in history.events
        if event.reset_type not in excluded
        and event.operation == "mention"
        and event.update_index is not None
    ]
    change_pool = [
        (history.history_id, event)
        for history in histories
        for event in history.events
        if event.reset_type not in excluded
        and event.operation in CHANGED_OPERATIONS
        and event.update_index is not None
    ]
    ordinary_pool = []
    fake_pool = []
    for history in histories:
        event_messages = {
            int(event.update_index)
            for event in history.events
            if event.update_index is not None
        } | set(history.setting_indices)
        ordinary_pool.extend(
            (history.history_id, index)
            for index in history.user_indices
            if index not in event_messages
        )
        for fake_index in sorted(set(int(value) for value in fake_settings.get(history.history_id, []))):
            if fake_index in event_messages:
                continue
            later = next(
                (
                    index
                    for index in history.user_indices
                    if index > fake_index and index not in set(history.setting_indices)
                ),
                None,
            )
            if later is not None:
                fake_pool.append((history.history_id, fake_index, int(later)))
    rows = []
    category_counts = Counter()
    fallback_counts = Counter()
    shortfall_counts = Counter()
    for history in histories:
        changed = [
            event
            for event in history.events
            if event.reset_type not in excluded
            and event.operation in CHANGED_OPERATIONS
            and event.update_index
        ]
        for event in changed:
            rng = random.Random(f"{seed}:{history.history_id}:{event.setting_id}")
            setting = event.setting_index
            update = int(event.update_index)
            source_id = f"{history.history_id}|{event.setting_id}|{setting}|{update}"
            rows.append(
                {
                    "example_id": f"{source_id}|positive",
                    "history_id": history.history_id,
                    "base_id": history.base_id,
                    "source_positive_id": source_id,
                    "setting_message_index": setting,
                    "message_index": update,
                    "setting_text_private": str(history.messages[setting].get("content", "")),
                    "message_text_private": str(history.messages[update].get("content", "")),
                    "label": 1,
                    "negative_kind": "positive",
                    "reset_type": event.reset_type,
                    "operation": event.operation,
                    "ambiguity": event.ambiguity,
                }
            )
            class_order = ("mention", "other_change", "ordinary", "predicted_setting")
            target_per_class = negatives_per_positive // len(class_order)
            selected: list[tuple[str, str, int, int]] = []

            same_mentions = [
                (history.history_id, other)
                for other in history.events
                if other.operation == "mention"
                and other.reset_type not in excluded
                and other.update_index is not None
                and int(other.update_index) > setting
            ]
            global_mentions = [
                value
                for value in mention_pool
                if value not in same_mentions
            ]
            rng.shuffle(same_mentions)
            mention_values = same_mentions[:target_per_class]
            remaining = target_per_class - len(mention_values)
            if remaining > 0:
                mention_values.extend(
                    rng.sample(global_mentions, min(remaining, len(global_mentions)))
                )
            for source_history, other in mention_values:
                selected.append(
                    (
                        "mention",
                        source_history,
                        setting,
                        int(other.update_index),
                    )
                )
            fallback_counts["mention_same_history"] += sum(
                source_history == history.history_id
                for source_history, _event in mention_values
            )
            fallback_counts["mention_other_history"] += sum(
                source_history != history.history_id
                for source_history, _event in mention_values
            )

            same_changes = [
                (history.history_id, other)
                for other in history.events
                if other.operation in CHANGED_OPERATIONS
                and other.reset_type not in excluded
                and other.setting_id != event.setting_id
                and other.update_index is not None
                and int(other.update_index) > setting
            ]
            global_changes = [
                value
                for value in change_pool
                if value not in same_changes
                and value[1].setting_id != event.setting_id
            ]
            rng.shuffle(same_changes)
            change_values = same_changes[:target_per_class]
            remaining = target_per_class - len(change_values)
            if remaining > 0:
                change_values.extend(
                    rng.sample(global_changes, min(remaining, len(global_changes)))
                )
            for source_history, other in change_values:
                selected.append(
                    (
                        "other_change",
                        source_history,
                        setting,
                        int(other.update_index),
                    )
                )

            update_messages = {
                int(other.update_index)
                for other in history.events
                if other.update_index is not None
            }
            setting_messages = set(history.setting_indices)
            ordinary_values = [
                index
                for index in history.user_indices
                if index > setting
                and index not in update_messages
                and index not in setting_messages
            ]
            rng.shuffle(ordinary_values)
            global_ordinary = [
                value
                for value in ordinary_pool
                if value[0] != history.history_id
            ]
            ordinary_values = [
                (history.history_id, int(index))
                for index in ordinary_values
            ]
            selected_ordinary = ordinary_values[:target_per_class]
            remaining = target_per_class - len(selected_ordinary)
            if remaining > 0:
                selected_ordinary.extend(
                    rng.sample(global_ordinary, min(remaining, len(global_ordinary)))
                )
            for source_history, update_index in selected_ordinary:
                selected.append(
                    (
                        "ordinary",
                        source_history,
                        setting,
                        int(update_index),
                    )
                )

            fake_values = _negative_candidates(
                history,
                event,
                fake_settings.get(history.history_id, []),
                excluded,
            )["predicted_setting"]
            global_fake_values = [
                value
                for value in fake_pool
                if value[0] != history.history_id
            ]
            fake_values = [
                (history.history_id, left, right)
                for left, right in fake_values
            ]
            selected_fake = fake_values[:target_per_class]
            remaining = target_per_class - len(selected_fake)
            if remaining > 0:
                selected_fake.extend(
                    rng.sample(global_fake_values, min(remaining, len(global_fake_values)))
                )
            for source_history, left, right in selected_fake:
                selected.append(
                    (
                        "predicted_setting",
                        source_history,
                        int(left),
                        int(right),
                    )
                )

            for kind in class_order:
                count = sum(value[0] == kind for value in selected)
                shortfall_counts[kind] += max(0, target_per_class - count)
            if len(selected) < negatives_per_positive:
                fallback_pool = [
                    ("ordinary", source_history, setting, int(index))
                    for source_history, index in ordinary_values
                    if (source_history, index) not in {
                        (value[1], value[3])
                        for value in selected
                    }
                ]
                needed = negatives_per_positive - len(selected)
                selected.extend(fallback_pool[:needed])
                fallback_counts["shortfall_fill"] += min(needed, len(fallback_pool))
            while len(selected) < negatives_per_positive and ordinary_values:
                source_history, index = ordinary_values[
                    (negatives_per_positive - len(selected) - 1) % len(ordinary_values)
                ]
                selected.append(
                    ("ordinary", source_history, setting, int(index))
                )
                fallback_counts["duplicate_ordinary_fill"] += 1
            if len(selected) < negatives_per_positive:
                raise ValueError(
                    f"not enough negatives for {source_id}: "
                    f"{len(selected)}/{negatives_per_positive}"
                )
            for offset, (kind, source_history_id, left, right) in enumerate(selected):
                category_counts[kind] += 1
                source_history = history_lookup[source_history_id]
                setting_history = (
                    source_history
                    if kind == "predicted_setting"
                    else history
                )
                rows.append(
                    {
                        "example_id": f"{source_id}|negative|{offset:02d}",
                        "history_id": history.history_id,
                        "base_id": history.base_id,
                        "source_positive_id": source_id,
                        "setting_message_index": int(left),
                        "message_index": int(right),
                        "setting_text_private": str(
                            setting_history.messages[int(left)].get("content", "")
                        ),
                        "message_text_private": str(
                            source_history.messages[int(right)].get("content", "")
                        ),
                        "source_history_id": source_history_id,
                        "label": 0,
                        "negative_kind": kind,
                        "reset_type": event.reset_type,
                        "operation": event.operation,
                        "ambiguity": event.ambiguity,
                    }
                )
    report = {
        "examples": len(rows),
        "positives": sum(int(row["label"]) for row in rows),
        "negatives": sum(1 - int(row["label"]) for row in rows),
        "by_negative_kind": dict(sorted(category_counts.items())),
        "mention_fallback_counts": dict(sorted(fallback_counts.items())),
        "shortfall_counts_before_fill": dict(sorted(shortfall_counts.items())),
        "by_type": dict(sorted(Counter(row["reset_type"] for row in rows if row["label"]).items())),
        "by_operation": dict(sorted(Counter(row["operation"] for row in rows if row["label"]).items())),
        "by_ambiguity": dict(sorted(Counter(row["ambiguity"] for row in rows if row["label"]).items())),
    }
    return rows, report


def dataset_composition(histories: Iterable[HistoryRecord], examples: Iterable[dict]) -> dict[str, Any]:
    histories = list(histories)
    examples = list(examples)
    return {
        "histories": len(histories),
        "base_dialogues": len({history.base_id for history in histories}),
        "user_messages": sum(len(history.user_indices) for history in histories),
        "setting_events": sum(len(history.events) for history in histories),
        "truth_pairs": sum(len(truth_pairs(history)) for history in histories),
        "examples": len(examples),
        "positive_examples": sum(int(row.get("label", 0)) for row in examples),
        "negative_examples": sum(1 - int(row.get("label", 0)) for row in examples),
        "by_type": dict(
            sorted(
                Counter(
                    event.reset_type
                    for history in histories
                    for event in history.events
                ).items()
            )
        ),
    }


def overlap_counts(
    split_base_ids_map: dict[str, Iterable[str]],
    *,
    external: dict[str, Iterable[str]] | None = None,
) -> dict[str, int]:
    sets = {key: {str(value) for value in values} for key, values in split_base_ids_map.items()}
    report = {}
    keys = sorted(sets)
    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            report[f"{left}__{right}"] = len(sets[left] & sets[right])
    for key, values in (external or {}).items():
        outside = {str(value) for value in values}
        for split in keys:
            report[f"{split}__{key}"] = len(sets[split] & outside)
    return report


def phrase_occurrence_counts(
    histories: Iterable[HistoryRecord],
    phrases: Iterable[str],
) -> dict[str, int]:
    messages = [
        norm(str(message.get("content", "")))
        for history in histories
        for message in history.messages
    ]
    output = {}
    for phrase in phrases:
        normalized = norm(str(phrase))
        output[str(phrase)] = sum(message.count(normalized) for message in messages) if normalized else 0
    return output


def locate_pairs(
    history: HistoryRecord,
    setting_scores: dict[int, float],
    pair_scores: dict[tuple[int, int], float],
    *,
    setting_threshold: float,
    pair_threshold: float,
) -> set[tuple[int, int]]:
    candidates = [
        index
        for index in history.user_indices
        if float(setting_scores.get(index, float("-inf"))) >= setting_threshold
    ]
    output = set()
    for setting in candidates:
        accepted = [
            update
            for update in history.user_indices
            if update > setting
            and float(pair_scores.get((setting, update), float("-inf"))) >= pair_threshold
        ]
        if accepted:
            output.add((setting, max(accepted)))
    return output


def setting_detection_metrics(
    histories: Iterable[HistoryRecord],
    setting_scores: dict[str, dict[int, float]],
    threshold: float,
) -> dict[str, Any]:
    histories = list(histories)
    truth_total = sum(len(history.setting_indices) for history in histories)
    matched = sum(
        int(float(setting_scores.get(history.history_id, {}).get(index, float("-inf"))) >= threshold)
        for history in histories
        for index in history.setting_indices
    )
    candidates = {
        history.history_id: sum(
            float(setting_scores.get(history.history_id, {}).get(index, float("-inf"))) >= threshold
            for index in history.user_indices
        )
        for history in histories
    }
    return {
        "threshold": threshold,
        "truth_settings": truth_total,
        "matched_settings": matched,
        "setting_recall": matched / truth_total if truth_total else None,
        "candidate_settings": sum(candidates.values()),
        "mean_candidates_per_history": (
            sum(candidates.values()) / len(histories) if histories else None
        ),
    }


def detector_metrics(
    histories: Iterable[HistoryRecord],
    predictions: dict[str, set[tuple[int, int]]],
    *,
    candidate_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    histories = list(histories)
    truth_by_history = {history.history_id: truth_pairs(history) for history in histories}
    event_history = {
        id(event): history.history_id
        for history in histories
        for event in history.events
    }
    predicted_total = sum(len(predictions.get(history.history_id, set())) for history in histories)
    predicted_correct = sum(
        len(predictions.get(history.history_id, set()) & truth_by_history[history.history_id])
        for history in histories
    )
    changed_events = [
        event
        for history in histories
        for event in history.events
        if event.operation in CHANGED_OPERATIONS and event.update_index is not None
    ]
    exact_hits = [
        event
        for event in changed_events
        if (event.setting_index, int(event.update_index))
        in predictions.get(event_history[id(event)], set())
    ]
    update_truth = {
        (history.history_id, int(event.update_index))
        for history in histories
        for event in history.events
        if event.operation in CHANGED_OPERATIONS and event.update_index is not None
    }
    update_hits = {
        (history.history_id, update)
        for history in histories
        for _setting, update in predictions.get(history.history_id, set())
        if (history.history_id, update) in update_truth
    }

    def false_rate(operation: str) -> tuple[int, int, float | None]:
        events = [
            (history, event)
            for history in histories
            for event in history.events
            if event.operation == operation
        ]
        false = sum(
            any(left == event.setting_index for left, _right in predictions.get(history.history_id, set()))
            for history, event in events
        )
        return false, len(events), false / len(events) if events else None

    keep_false, keep_n, keep_rate = false_rate("keep")
    mention_false, mention_n, mention_rate = false_rate("mention")

    def slice_metrics(key) -> dict[str, Any]:
        selected = [event for event in changed_events if key(event)]
        matched = 0
        for event in selected:
            matched += int(
                (event.setting_index, int(event.update_index))
                in predictions.get(event_history[id(event)], set())
            )
        return {
            "n": len(selected),
            "matched": matched,
            "exact_pair_recall": matched / len(selected) if selected else None,
        }

    return {
        "histories": len(histories),
        "base_dialogues": len({history.base_id for history in histories}),
        "changed_events": len(changed_events),
        "truth_pairs": sum(len(values) for values in truth_by_history.values()),
        "matched_pairs": len(exact_hits),
        "exact_pair_recall": len(exact_hits) / len(changed_events) if changed_events else None,
        "update_only_truth": len(update_truth),
        "update_only_hits": len(update_hits),
        "update_only_recall": len(update_hits) / len(update_truth) if update_truth else None,
        "predicted_pairs": predicted_total,
        "predicted_correct": predicted_correct,
        "pair_precision": predicted_correct / predicted_total if predicted_total else None,
        "keep_false": keep_false,
        "keep_n": keep_n,
        "keep_false_rate": keep_rate,
        "mention_false": mention_false,
        "mention_n": mention_n,
        "mention_false_rate": mention_rate,
        "mean_setting_candidates": (
            sum((candidate_counts or {}).get(history.history_id, 0) for history in histories)
            / len(histories)
            if histories
            else None
        ),
        "by_type": {
            reset_type: slice_metrics(lambda event, reset_type=reset_type: event.reset_type == reset_type)
            for reset_type in sorted({event.reset_type for event in changed_events})
        },
        "by_operation": {
            operation: slice_metrics(lambda event, operation=operation: event.operation == operation)
            for operation in sorted({event.operation for event in changed_events})
        },
        "by_ambiguity": {
            ambiguity: slice_metrics(lambda event, ambiguity=ambiguity: event.ambiguity == ambiguity)
            for ambiguity in sorted({event.ambiguity for event in changed_events})
        },
        "gated": (
            (len(exact_hits) / len(changed_events) >= 0.5 if changed_events else False)
            and (
                predicted_correct / predicted_total >= 0.8
                if predicted_total
                else False
            )
        ),
    }


def tune_thresholds(
    histories: Iterable[HistoryRecord],
    setting_scores: dict[str, dict[int, float]],
    pair_scores: dict[str, dict[tuple[int, int], float]],
    *,
    precision_target: float = 0.9,
    max_setting_thresholds: int = 80,
    max_pair_thresholds: int = 80,
) -> tuple[dict[str, float | int | None], dict[str, Any]]:
    """Tune both inference thresholds on validation histories only."""
    histories = list(histories)
    setting_values = sorted(
        {float(value) for history in histories for value in setting_scores.get(history.history_id, {}).values()}
    )
    pair_values = sorted(
        {float(value) for history in histories for value in pair_scores.get(history.history_id, {}).values()}
    )

    def quantile_grid(values: list[float], maximum: int) -> list[float]:
        if not values:
            return [float("inf")]
        if len(values) <= maximum:
            return values
        step = (len(values) - 1) / (maximum - 1)
        return sorted({values[round(index * step)] for index in range(maximum)})

    setting_grid = quantile_grid(setting_values, max_setting_thresholds)
    pair_grid = quantile_grid(pair_values, max_pair_thresholds)
    latest_pair: dict[str, list[dict[int, int]]] = {}
    for history in histories:
        history_scores = pair_scores.get(history.history_id, {})
        per_setting = {
            setting: [
                (update, float(score))
                for (candidate_setting, update), score in history_scores.items()
                if candidate_setting == setting and update > setting
            ]
            for setting in history.user_indices
        }
        for values in per_setting.values():
            values.sort(key=lambda row: row[0], reverse=True)
        latest_pair[history.history_id] = [
            {
                setting: next(
                    (update for update, score in values if score >= pair_threshold),
                    -1,
                )
                for setting, values in per_setting.items()
            }
            for pair_threshold in pair_grid
        ]
    best = None
    best_metrics = None
    for setting_threshold in setting_grid:
        candidates = {
            history.history_id: [
                index
                for index in history.user_indices
                if float(setting_scores.get(history.history_id, {}).get(index, float("-inf")))
                >= setting_threshold
            ]
            for history in histories
        }
        for pair_index, pair_threshold in enumerate(pair_grid):
            predictions = {}
            for history in histories:
                predictions[history.history_id] = {
                    (setting, latest_pair[history.history_id][pair_index][setting])
                    for setting in candidates[history.history_id]
                    if latest_pair[history.history_id][pair_index].get(setting, -1) >= 0
                }
            metrics = detector_metrics(
                histories,
                predictions,
                candidate_counts={key: len(value) for key, value in candidates.items()},
            )
            precision = metrics["pair_precision"]
            recall = metrics["exact_pair_recall"]
            if precision is None or recall is None or precision < precision_target:
                continue
            key = (recall, precision, -(metrics["mean_setting_candidates"] or 0.0))
            if best is None or key > best:
                best = key
                best_metrics = metrics
                best_thresholds = {
                    "setting": setting_threshold,
                    "pair": pair_threshold,
                }
    if best is None:
        return (
            {
                "setting": float("inf"),
                "pair": float("inf"),
                "precision_target_met": False,
            },
            {
                "reason": "no threshold pair reached the precision target",
                "precision_target": precision_target,
            },
        )
    return (
        {
            **best_thresholds,
            "precision_target": precision_target,
            "precision_target_met": True,
        },
        best_metrics,
    )
