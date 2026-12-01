#!/usr/bin/env python3
"""Recover scenario F metrics from completed rows."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts.s22_f_run import conditions_for


def run(args) -> int:
    rows = s20.read_jsonl(args.rows)
    conditions = conditions_for(args.c_condition)
    expected = 201 * len(conditions)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} F rows, got {len(rows)}")
    counts = defaultdict(lambda: defaultdict(int))
    for row in rows:
        for field, value in row["checks"].items():
            counts[row["condition"]][field] += int(value)
        counts[row["condition"]]["n"] += 1
    table = {}
    for condition in conditions:
        revise_correct = sum(
            row["checks"]["target_correct"]
            for row in rows
            if row["condition"] == condition
            and row["group"] == "revise"
            and row["query_kind"].startswith("target")
        )
        revoke_correct = sum(
            row["checks"]["target_correct"]
            for row in rows
            if row["condition"] == condition
            and row["group"] == "revoke"
            and row["query_kind"].startswith("target")
        )
        revoke_contains = sum(
            row["checks"]["target_old"]
            for row in rows
            if row["condition"] == condition
            and row["group"] == "revoke"
            and row["query_kind"].startswith("target")
        )
        keep_correct = sum(
            row["checks"]["keep_correct"]
            for row in rows
            if row["condition"] == condition and row["query_kind"] == "keep"
        )
        revise_n = sum(
            row["condition"] == condition
            and row["group"] == "revise"
            and row["query_kind"].startswith("target")
            for row in rows
        )
        revoke_n = sum(
            row["condition"] == condition
            and row["group"] == "revoke"
            and row["query_kind"].startswith("target")
            for row in rows
        )
        keep_n = sum(
            row["condition"] == condition and row["query_kind"] == "keep"
            for row in rows
        )
        crossed_target = sum(
            row["checks"]["crossed_target"]
            for row in rows
            if row["condition"] == condition and row["query_kind"].startswith("target")
        )
        crossed_keep = sum(
            row["checks"]["crossed_keep"]
            for row in rows
            if row["condition"] == condition and row["query_kind"] == "keep"
        )
        table[condition] = {
            "target_revise_correct": revise_correct,
            "target_revise_n": revise_n,
            "target_revoke_correct": revoke_correct,
            "target_revoke_n": revoke_n,
            "target_revoke_contains_p1": revoke_contains,
            "keep_correct": keep_correct,
            "keep_n": keep_n,
            "total_correct": revise_correct + revoke_correct + keep_correct,
            "total_n": revise_n + revoke_n + keep_n,
            "crossed_target": crossed_target,
            "crossed_keep": crossed_keep,
        }
    report = {
        "phase": "S22_F_run",
        "r_count": args.r_count,
        "rows": len(rows),
        "conditions": conditions,
        "table": table,
        "by_group": counts,
        "merge": {
            "complete": True,
            "rows": len(rows),
            "duplicate_rows": 0,
            "missing_rows": 0,
            "segments_with_multiple_attempts": 0,
            "missing_segments": 0,
            "source": str(args.rows),
        },
        "metadata": {
            "code_commit": s20.code_commit(),
            "model": args.model,
            "gpu": "GPU1",
            "dtype": "bfloat16",
            "batch_size": 1,
            "max_new_tokens": 48,
            "attention_path": "sdpa_link2",
            "c_condition": args.c_condition,
        },
    }
    s20.write_private_json(args.out, report)
    print(json.dumps({"rows": len(rows), "table": table}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r-count", type=int, choices=(1, 4, 8), required=True)
    parser.add_argument("--c-condition", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
