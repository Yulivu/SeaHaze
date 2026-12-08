#!/usr/bin/env python3
"""Aggregate P1 S12 V-Steer rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.reset.metrics import paired_by_base, summarize_rows


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.scored)
    report = {"conditions": {}}
    for condition in sorted({str(row["condition"]) for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        report["conditions"][condition] = {
            "n": len(selected),
            "target": sum(float(row["gated_correct"]) for row in selected) / len(selected),
            "invalid_rate": sum(not bool(row["valid"]) for row in selected) / len(selected),
            "by_operation": summarize_rows(selected, "operation"),
            "by_type": summarize_rows(selected, "reset_type"),
            "by_ambiguity": summarize_rows(selected, "ambiguity"),
        }
    report["paired"] = {
        "v-steer-given-none": paired_by_base(
            rows,
            left_condition="v-steer-given",
            right_condition="none",
            metric="gated_correct",
            draws=args.draws,
            seed=args.seed,
        ),
        "v-steer-given-v4-given": paired_by_base(
            rows,
            left_condition="v-steer-given",
            right_condition="v4-given",
            metric="gated_correct",
            draws=args.draws,
            seed=args.seed,
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
