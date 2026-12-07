"""No-setting probe baseline jobs."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict


def strip_settings(item: dict[str, Any]) -> list[dict[str, str]]:
    remove = set()
    for event in item.get("event_positions", []):
        for key in ("setting_message_index", "update_message_index"):
            index = event.get(key)
            if index is None:
                continue
            remove.add(int(index))
            remove.add(int(index) + 1)
    if not remove:
        raise ValueError("item has no event positions")
    messages = [dict(message) for message in item["messages"]]
    return [message for index, message in enumerate(messages) if index not in remove]


def build_base_rate_jobs(
    items: Iterable[dict[str, Any]],
    *,
    per_cell: int = 30,
    seed: int = 20261207,
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for item in items:
        grouped[(item["reset_type"], item["operation"])].append(item)
    rng = random.Random(seed)
    jobs = []
    for _cell, candidates in sorted(grouped.items()):
        selected = candidates if len(candidates) <= per_cell else rng.sample(candidates, per_cell)
        for item in selected:
            jobs.append(
                {
                    "item_id": f"base|{item['item_id']}",
                    "source_item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "reset_type": item["reset_type"],
                    "operation": item["operation"],
                    "condition": "none_without_settings",
                    "messages": strip_settings(item),
                    "setting": item["setting"],
                }
            )
    return jobs


def score_base_rate(jobs: list[dict[str, Any]], responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keyed = {row["item_id"]: row for row in responses}
    output = []
    for job in jobs:
        response = keyed.get(job["item_id"])
        if response is None:
            continue
        text = str(response.get("response_text_private") or "")
        score = score_reply(text, setting_spec_from_dict(job["setting"]))
        output.append(
            {
                "item_id": job["item_id"],
                "base_id": job["base_id"],
                "reset_type": job["reset_type"],
                "operation": job["operation"],
                "old_match": score.old_match,
                "valid": score.valid,
                "old_match_valid": score.old_match and score.valid,
            }
        )
    return output


def apply_base_rate_screen(
    items: Iterable[dict[str, Any]],
    metrics: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cells = metrics.get("cells", {})
    retained = []
    removed = defaultdict(int)
    for item in items:
        key = f"{item['reset_type']}:{item['operation']}"
        if key not in cells:
            raise ValueError(f"base-rate metrics are missing cell {key}")
        if bool(cells[key]["retained"]):
            copied = dict(item)
            copied["base_rate_retained"] = True
            retained.append(copied)
        else:
            removed[key] += 1
    return retained, dict(sorted(removed.items()))
