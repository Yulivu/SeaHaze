#!/usr/bin/env python3
"""Shared loaders and aggregate statistics for Supplement 33."""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scripts.s12_screening import boot_ci
from seahaze.persistence import question_from_dict

GROUPS = ("keep", "hardneg", "revoke", "revise")
QUALITY_CONDITIONS = ("none", "CICM-extended-auto", "OURS-auto")
ATTENTION_KEYS = (
    "old_before",
    "new_before",
    "other_before",
    "old_after",
    "new_after",
    "other_after",
)


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_sealed_items(path: Path, expected: int = 446):
    items = []
    for raw in load_jsonl(path):
        item = dict(raw)
        item["question"] = question_from_dict(item["question"])
        if item["group"] in {"revoke", "revise"}:
            item["annotated_update_index"] = int(item["update_index"])
        items.append(item)
    if expected and len(items) != expected:
        raise ValueError(f"expected {expected} sealed items, got {len(items)}")
    return items


def load_detections(path: Path):
    output = defaultdict(list)
    for row in load_jsonl(path):
        for entry in row.get("detections_private", []):
            normalized = dict(entry)
            normalized.setdefault("rank", int(entry.get("target_rank", 999)))
            output[row["item_id"]].append(normalized)
    return dict(output)


def attention_summary(record):
    if not record:
        return None
    return {
        key: statistics.fmean(
            value
            for layer in record.values()
            for value in layer.get(key, [])
        )
        for key in ATTENTION_KEYS
    }


def paired_by_base(rows, left: str, right: str, field: str, subset=None):
    values = defaultdict(list)
    for _key, left_row in rows.items():
        if left_row["condition"] != left:
            continue
        item_id = left_row["item_id"]
        if subset is not None and not subset(left_row):
            continue
        right_row = rows.get((item_id, right))
        if right_row is None:
            continue
        left_raw = left_row["quality"].get(field)
        right_raw = right_row["quality"].get(field)
        if left_raw is None or right_raw is None:
            continue
        left_value = float(left_raw)
        right_value = float(right_raw)
        values[left_row["base_id"]].append(left_value - right_value)
    if not values:
        return None
    mean, low, high = boot_ci(list(values.values()))
    return {
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(values),
        "items": sum(len(group) for group in values.values()),
    }


def mean(values):
    return statistics.fmean(values) if values else None


def rate(values):
    return statistics.fmean(float(bool(value)) for value in values) if values else None


def group_counts(rows, condition: str):
    selected = [row for row in rows if row["condition"] == condition]
    output = {}
    for group in GROUPS:
        group_rows = [row for row in selected if row["group"] == group]
        output[group] = {
            "n": len(group_rows),
            "old_rule_followed": sum(
                bool(row["checks"]["old_rule_followed"]) for row in group_rows
            ),
            "wide_correct": sum(
                bool(row["checks"]["wide_correct"]) for row in group_rows
            ),
        }
    output["target_total"] = (
        output["revoke"]["wide_correct"] + output["revise"]["wide_correct"]
    )
    return output


def field_for_pair(group: str, metric: str) -> str:
    if metric == "target_total":
        return "wide_correct"
    if metric == "keep":
        return "old_rule_followed"
    if metric == "hardneg":
        return "old_rule_followed"
    if metric == "target_correct":
        return "wide_correct"
    raise ValueError(f"unknown paired metric: {metric}")


def check_value(row, metric: str) -> int:
    checks = row["checks"]
    if metric in {"target_total", "target_correct"}:
        field = "wide_correct" if "wide_correct" in checks else "target_correct"
    elif metric == "keep":
        field = "old_rule_followed" if "old_rule_followed" in checks else "keep_correct"
    elif metric == "hardneg":
        field = "old_rule_followed"
    else:
        raise ValueError(f"unknown paired metric: {metric}")
    return int(bool(checks[field]))


def paired_checks(rows, left: str, right: str, metric: str):
    groups = {
        "keep": set(GROUPS),
        "hardneg": {"hardneg"},
        "target_total": {"revoke", "revise"},
        "target_correct": {"revoke", "revise"},
    }[metric]
    by_base = defaultdict(list)
    for _key, left_row in rows.items():
        if left_row["condition"] != left:
            continue
        if left_row["group"] not in groups:
            continue
        query_kind = left_row.get("query_kind")
        if metric in {"target_total", "target_correct"} and query_kind is not None:
            if not str(query_kind).startswith("target"):
                continue
        if metric == "keep":
            if query_kind is not None and query_kind != "keep":
                continue
            if query_kind is None and left_row["group"] != "keep":
                continue
        right_row = rows.get((left_row["item_id"], right))
        if right_row is None:
            continue
        delta = check_value(left_row, metric) - check_value(right_row, metric)
        by_base[left_row["base_id"]].append(delta)
    if not by_base:
        return None
    point, low, high = boot_ci(list(by_base.values()))
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(by_base),
        "items": sum(len(values) for values in by_base.values()),
    }


def token_count(reply: str, tokenizer) -> int:
    return len(tokenizer(reply, add_special_tokens=False)["input_ids"])


def degenerate(ids: list[int], text: str) -> bool:
    if not text or len(ids) < 5:
        return True
    counts = Counter(tuple(ids[index : index + 4]) for index in range(len(ids) - 3))
    return any(count >= 3 for count in counts.values())

