#!/usr/bin/env python3
"""Merge saved Q5 scored rows into an all-dev aggregate table."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.metrics import (
    invalid_reason_counts,
    paired_by_base,
    summarize_rows,
)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args) -> int:
    items = _read_jsonl(args.items)
    expected = {str(item["item_id"]) for item in items}
    rows = []
    seen = set()
    for path in args.scored:
        for row in _read_jsonl(path):
            item_id = str(row["item_id"])
            key = (item_id, str(row["condition"]))
            if item_id not in expected or key in seen:
                continue
            seen.add(key)
            rows.append(row)
    conditions = sorted({str(row["condition"]) for row in rows})
    report = {
        "expected_items": len(items),
        "conditions": {},
        "missing": {
            condition: len(expected) - sum(
                row["condition"] == condition for row in rows
            )
            for condition in conditions
        },
        "paired_vs_none": {
            condition: paired_by_base(
                rows,
                left_condition=condition,
                right_condition="none",
                metric="gated_correct",
                draws=args.draws,
                seed=args.seed,
            )
            for condition in (
                "explicit",
                "ledger",
                "v4-auto",
                "v4-given",
            )
            if any(row["condition"] == condition for row in rows)
        },
        "run_pairs": (
            "none/latest come from S5; Q5 addition rows are separate runs; "
            "Q5 new conditions are mutually comparable only where launched together"
        ),
        "index_conditions": "SKIPPED_INDEX_UNRELIABLE",
    }
    for condition in conditions:
        selected = [row for row in rows if row["condition"] == condition]
        report["conditions"][condition] = {
            "n": len(selected),
            "overall": {
                "gated_score": sum(float(row["gated_correct"]) for row in selected) / len(selected),
                "raw_score": sum(float(row["raw_correct"]) for row in selected) / len(selected),
                "invalid_rate": sum(not bool(row["valid"]) for row in selected) / len(selected),
            },
            "by_operation": summarize_rows(selected, "operation"),
            "by_type": summarize_rows(selected, "reset_type"),
            "by_ambiguity": summarize_rows(selected, "ambiguity"),
            "invalid_reasons": invalid_reason_counts(selected),
        }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    merged = args.out / "q5_all_dev_scored_rows_private.jsonl"
    with merged.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    (args.out / "q5_all_dev_aggregate.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--scored", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
