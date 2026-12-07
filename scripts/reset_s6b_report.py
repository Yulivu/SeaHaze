#!/usr/bin/env python3
"""Merge and summarize ReSet S6b scored rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.reset.metrics import paired_by_base, summarize_rows


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _condition_rows(rows, condition):
    return [row for row in rows if row["condition"] == condition]


def _overall(rows):
    if not rows:
        return None
    return {
        "n": len(rows),
        "raw_score": sum(float(row["raw_correct"]) for row in rows) / len(rows),
        "gated_score": sum(float(row["gated_correct"]) for row in rows) / len(rows),
        "invalid_rate": sum(not bool(row["valid"]) for row in rows) / len(rows),
        "median_words": sorted(int(row["word_count"]) for row in rows)[len(rows) // 2],
    }


def run(args) -> int:
    rows = []
    for path in args.scored_rows:
        rows.extend(_read_jsonl(path))
    by_key = {}
    for row in rows:
        by_key.setdefault((row["item_id"], row["condition"]), row)
    conditions = (
        "none",
        "latest",
        "explicit",
        "ledger",
        "v4-auto",
        "v4-given",
        "VS-inf",
        "InstABoost-auto",
        "rewrite-auto",
        "CICM-original-auto",
        "CICM-extended-auto",
    )
    selected = list(by_key.values())
    report = {
        "items_expected": args.expected_items,
        "conditions": {},
        "missing_conditions": [],
    }
    for condition in conditions:
        condition_rows = _condition_rows(selected, condition)
        report["conditions"][condition] = {
            "overall": _overall(condition_rows),
            "by_operation": summarize_rows(condition_rows, "operation"),
            "by_type": summarize_rows(condition_rows, "reset_type"),
            "by_ambiguity": summarize_rows(condition_rows, "ambiguity"),
        }
    report["paired"] = {
        f"{condition}-none": paired_by_base(
            selected,
            left_condition=condition,
            right_condition="none",
            metric="gated_correct",
            draws=2000,
            seed=20261207,
        )
        for condition in (
            "latest",
            "explicit",
            "ledger",
            "v4-auto",
            "v4-given",
            "VS-inf",
            "InstABoost-auto",
            "rewrite-auto",
            "CICM-original-auto",
            "CICM-extended-auto",
        )
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "s6b_aggregate.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(args.out / "s6b_aggregate.json")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-rows", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-items", type=int, default=300)
    return run(parser.parse_args())


if __name__ == "__main__":
    main()
