#!/usr/bin/env python3
"""Shared helpers for Supplement 35 VS-P evaluations."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

from scripts import s33_common, s33_quality

ATTENTION_KEYS = (
    "old_before",
    "new_before",
    "user_before",
    "rest_before",
    "old_after",
    "new_after",
    "user_after",
    "rest_after",
)


def attention_summary(record):
    if not record:
        return None
    output = {}
    for key in ATTENTION_KEYS:
        values = [
            float(value)
            for layer in record.values()
            for value in layer.get(key, [])
        ]
        if values:
            output[key] = statistics.fmean(values)
    if not output:
        return None
    output["n"] = max(
        len(layer.get("old_before", [])) for layer in record.values()
    )
    return output


def mean_attention(values):
    if not values:
        return None
    output = {}
    for key in ATTENTION_KEYS:
        present = [float(value[key]) for value in values if key in value]
        if present:
            output[key] = statistics.fmean(present)
    output["items"] = len(values)
    return output


def quality_fields(model, tokenizer, query, ids, reply, eos, yes_ids, no_ids):
    score = s33_quality._coherence_score(
        model,
        tokenizer,
        {"messages": [{"role": "user", "content": str(query)}]},
        reply,
        eos,
        yes_ids,
        no_ids,
    )
    return {
        "response_tokens": len(ids),
        "degenerate": s33_common.degenerate(ids, reply),
        "coherence_score": score,
        "coherent": score > 0,
    }


def quality_summary(rows, condition):
    selected = [row for row in rows if row["condition"] == condition]
    return {
        "items": len(selected),
        "degenerate_rate": s33_common.rate(
            row["quality"]["degenerate"] for row in selected
        ),
        "coherent_rate": s33_common.rate(
            row["quality"]["coherent"] for row in selected
        ),
        "mean_response_tokens": s33_common.mean(
            row["quality"]["response_tokens"] for row in selected
        ),
    }


def merge_rows(rows_dir: Path, out: Path, expected: int):
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(rows_dir.glob("*.json"))
    ]
    if len(rows) != expected:
        raise ValueError(f"expected {expected} rows, got {len(rows)}")
    path = out / "responses_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    return rows


def pair_value(rows, left, right, metric):
    value = s33_common.paired_checks(rows, left, right, metric)
    if value is None:
        return None
    return {
        "mean": value["mean"],
        "ci_low": value["ci_low"],
        "ci_high": value["ci_high"],
        "base_dialogues": value["base_dialogues"],
        "items": value["items"],
    }


def paired_all(rows, left, right):
    return {
        metric: pair_value(rows, left, right, metric)
        for metric in ("target_total", "keep", "hardneg")
    }
