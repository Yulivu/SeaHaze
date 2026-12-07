#!/usr/bin/env python3
"""Aggregate scored ReSet S5 runs without exposing private text."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from seahaze.reset.metrics import (
    invalid_reason_counts,
    paired_by_base,
    summarize_rows,
)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_model(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("model must be NAME=SCORED_DIR")
    return name, Path(path)


def _summarize(rows: list[dict]) -> dict:
    return {
        "overall": {
            "n": len(rows),
            "raw_score": statistics.fmean(float(row.get("raw_correct", False)) for row in rows),
            "gated_score": statistics.fmean(float(row.get("gated_correct", False)) for row in rows),
            "invalid_rate": statistics.fmean(not row.get("valid", False) for row in rows),
            "median_words": statistics.median(int(row.get("word_count", 0)) for row in rows),
        },
        "by_operation": summarize_rows(rows, "operation"),
        "by_type": summarize_rows(rows, "reset_type"),
        "by_ambiguity": summarize_rows(rows, "ambiguity"),
        "by_history": summarize_rows(rows, "history_tokens"),
        "invalid_reasons": invalid_reason_counts(rows),
    }


def run(args) -> int:
    report = {"models": {}}
    accepted_ids = None
    if args.accepted_items:
        accepted_ids = {
            str(item["item_id"])
            for item in _read_jsonl(args.accepted_items)
            if item.get("judge_accepted", False)
        }
    for name, score_dir in args.model:
        rows = _read_jsonl(score_dir / "scored_rows_private.jsonl")
        if accepted_ids is not None:
            rows = [row for row in rows if str(row["item_id"]) in accepted_ids]
        conditions = defaultdict(list)
        for row in rows:
            conditions[str(row["condition"])].append(row)
        model_report = {
            "conditions": {condition: _summarize(selected) for condition, selected in sorted(conditions.items())},
            "latest_minus_none": {},
        }
        for metric in ("raw_correct", "gated_correct"):
            model_report["latest_minus_none"][metric] = paired_by_base(
                rows,
                left_condition="latest",
                right_condition="none",
                metric=metric,
                draws=args.draws,
                seed=args.seed,
            )
        report["models"][name] = model_report
    report["definitions"] = {
        "latest_minus_none": "paired by base dialogue; latest minus none",
        "lva": "not separately defined in the taskbook; latest_minus_none.gated_correct is reported instead",
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "s5_aggregate.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"models": sorted(report["models"]), "out": str(path)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", type=_parse_model, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accepted-items", type=Path)
    parser.add_argument("--draws", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
