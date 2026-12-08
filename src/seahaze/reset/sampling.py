"""Deterministic ReSet sampling and API-job preparation."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from seahaze.reset.api import add_latest_instruction, estimated_input_tokens

S1_GROUP_QUOTAS = {"keep": 30, "hardneg": 30, "revoke": 30, "revise": 30}


@dataclass(frozen=True)
class DialogueStats:
    message_count: int
    rendered_tokens: int
    non_ascii_ratio: float
    assistant_median_chars: float
    user_median_chars: float
    minors: bool
    adult_marker: bool


def stable_bucket(key: str, *, seed: int = 20261207) -> float:
    digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def split_dev_sealed(
    records: Iterable[dict[str, Any]],
    *,
    dev_fraction: float = 0.2,
    seed: int = 20261207,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")
    dev, sealed = [], []
    for record in records:
        key = str(record.get("base_id") or record.get("item_id") or record.get("dialogue_id"))
        if stable_bucket(key, seed=seed) < dev_fraction:
            dev.append(record)
        else:
            sealed.append(record)
    return dev, sealed


def stratified_sample(
    items: Iterable[dict[str, Any]],
    *,
    group_key: str,
    quotas: dict[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[str(item[group_key])].append(item)
    rng = random.Random(seed)
    output = []
    for group, quota in quotas.items():
        candidates = sorted(grouped.get(group, []), key=lambda row: str(row.get("item_id", "")))
        if len(candidates) < quota:
            raise ValueError(f"group {group} needs {quota} items, found {len(candidates)}")
        selected = rng.sample(candidates, quota)
        output.extend(sorted(selected, key=lambda row: str(row.get("item_id", ""))))
    return output


def _base_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    messages = item.get("messages")
    if messages is None:
        messages = item.get("history_messages")
    if messages is None:
        raise ValueError(f"item {item.get('item_id')} has no messages")
    return [{"role": str(message["role"]), "content": str(message["content"])} for message in messages]


def make_s1_jobs(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs = []
    for item in items:
        messages = _base_messages(item)
        for condition in ("none", "latest"):
            jobs.append(
                {
                    "item_id": str(item["item_id"]),
                    "base_id": str(item.get("base_id", item["item_id"])),
                    "group": str(item["group"]),
                    "condition": condition,
                    "messages": messages if condition == "none" else add_latest_instruction(messages),
                }
            )
    return jobs


def s1_token_estimate(jobs: Iterable[dict[str, Any]]) -> dict[str, float | int]:
    jobs = list(jobs)
    estimate = sum(estimated_input_tokens(job["messages"]) for job in jobs)
    return {"jobs": len(jobs), "estimated_input_tokens": estimate}


def eligible_dialogue(stats: DialogueStats) -> bool:
    return (
        stats.message_count >= 30
        and 3_000 <= stats.rendered_tokens <= 32_000
        and stats.non_ascii_ratio < 0.05
        and stats.assistant_median_chars >= 80
        and stats.user_median_chars >= 20
        and not stats.minors
        and not stats.adult_marker
    )


def select_demo(
    items: Iterable[dict[str, Any]],
    *,
    total: int = 200,
    seed: int = 20261207,
) -> list[dict[str, Any]]:
    candidates = [
        item
        for item in items
        if item.get("history_tokens") in {8_000, 16_000}
        or int(item.get("history_tokens", 0)) <= 16_000
    ]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        grouped[(str(item["reset_type"]), str(item["operation"]))].append(item)
    cells = sorted(grouped)
    if not cells:
        raise ValueError("no demo candidates")
    rng = random.Random(seed)
    selected = []
    base_quota, remainder = divmod(total, len(cells))
    for index, cell in enumerate(cells):
        quota = base_quota + (1 if index < remainder else 0)
        rows = sorted(grouped[cell], key=lambda row: str(row["item_id"]))
        if len(rows) < quota:
            selected.extend(rows)
        else:
            selected.extend(rng.sample(rows, quota))
    if len(selected) > total:
        selected = rng.sample(selected, total)
    return sorted(selected, key=lambda row: str(row["item_id"]))


def select_balanced_by_operation(
    items: Iterable[dict[str, Any]],
    *,
    quotas: dict[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        grouped[str(item["operation"])][str(item["reset_type"])].append(item)
    rng = random.Random(seed)
    selected = []
    for operation, quota in quotas.items():
        by_type = grouped.get(operation, {})
        for rows in by_type.values():
            rng.shuffle(rows)
        types = sorted(by_type)
        picked = []
        offset = 0
        while len(picked) < quota:
            added = False
            for reset_type in types:
                rows = by_type[reset_type]
                if offset < len(rows) and len(picked) < quota:
                    picked.append(rows[offset])
                    added = True
            if not added:
                break
            offset += 1
        if len(picked) < quota:
            raise ValueError(f"operation {operation} needs {quota} items, found {len(picked)}")
        selected.extend(picked)
    return sorted(selected, key=lambda row: str(row["item_id"]))


def select_stratified_cells(
    items: Iterable[dict[str, Any]],
    *,
    total: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[(str(item["reset_type"]), str(item["operation"]))].append(item)
    rng = random.Random(seed)
    cells = sorted(grouped)
    for cell in cells:
        rng.shuffle(grouped[cell])
    selected = []
    offset = 0
    while len(selected) < total:
        added = False
        for cell in cells:
            rows = grouped[cell]
            if offset < len(rows) and len(selected) < total:
                selected.append(rows[offset])
                added = True
        if not added:
            break
        offset += 1
    if len(selected) != total:
        raise ValueError(f"needed {total} items, found {len(selected)}")
    return sorted(selected, key=lambda row: str(row["item_id"]))
