#!/usr/bin/env python3
"""Aggregate scored P4 behavior suites and paired differences."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from seahaze.reset.metrics import invalid_reason_counts, paired_by_base, summarize_rows


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_model(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("model must be NAME=SCORED_DIR")
    return name, Path(path)


def _parse_comparison(value: str) -> tuple[str, str]:
    left, separator, right = value.partition(":")
    if not separator or not left or not right:
        raise argparse.ArgumentTypeError("comparison must be LEFT:RIGHT")
    return left, right


def _overall(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "raw_score": statistics.fmean(float(row.get("raw_correct", False)) for row in rows),
        "gated_score": statistics.fmean(float(row.get("gated_correct", False)) for row in rows),
        "invalid_rate": statistics.fmean(not row.get("valid", False) for row in rows),
        "median_words": statistics.median(int(row.get("word_count", 0)) for row in rows),
    }


def _markdown(report: dict) -> str:
    lines = [f"# P4 {report['suite']} behavior", ""]
    for model, values in report["models"].items():
        lines.extend(
            [
                f"## {model}",
                "",
                "| Condition | n | raw | gated | invalid | median words |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for condition, value in values["conditions"].items():
            row = value["overall"]
            lines.append(
                f"| {condition} | {row['n']} | {row['raw_score']:.4f} | "
                f"{row['gated_score']:.4f} | {row['invalid_rate']:.4f} | "
                f"{row['median_words']:.1f} |"
            )
        if values["paired"]:
            lines.extend(
                [
                    "",
                    "| Pair | mean | 95% low | 95% high | bases | items |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for pair, interval in values["paired"].items():
                if interval is None:
                    lines.append(f"| {pair} | NA | NA | NA | 0 | 0 |")
                else:
                    lines.append(
                        f"| {pair} | {interval['mean']:.4f} | {interval['ci_low']:.4f} | "
                        f"{interval['ci_high']:.4f} | {interval['base_dialogues']} | "
                        f"{interval['items']} |"
                    )
        types = sorted(
            {
                reset_type
                for value in values["conditions"].values()
                    for reset_type in value.get("by_type", {})
            }
        )
        conditions = sorted(values["conditions"])
        if types:
            lines.extend(
                [
                    "",
                    "| Type | " + " | ".join(conditions) + " |",
                    "|---|" + "|".join("---:" for _condition in conditions) + "|",
                ]
            )
            for reset_type in types:
                cells = []
                for condition in conditions:
                    value = values["conditions"][condition].get("by_type", {}).get(reset_type)
                    cells.append("NA" if value is None else f"{value['gated_score']:.4f}")
                lines.append(f"| {reset_type} | " + " | ".join(cells) + " |")
        operations = sorted(
            {
                operation
                for value in values["conditions"].values()
                for operation in value.get("by_operation", {})
            }
        )
        if operations:
            lines.extend(
                [
                    "",
                    "| Operation | " + " | ".join(conditions) + " |",
                    "|---|" + "|".join("---:" for _condition in conditions) + "|",
                ]
            )
            for operation in operations:
                cells = []
                for condition in conditions:
                    value = values["conditions"][condition].get("by_operation", {}).get(operation)
                    cells.append("NA" if value is None else f"{value['gated_score']:.4f}")
                lines.append(f"| {operation} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(
        [
            "## Definitions",
            "",
            "- Gated score is valid and correct.",
            "- Paired differences resample base dialogues.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    report = {
        "suite": args.suite,
        "models": {},
        "comparisons": [f"{left}:{right}" for left, right in args.comparison],
    }
    for name, score_dir in args.model:
        rows = _read_jsonl(score_dir / "scored_rows_private.jsonl")
        by_condition = defaultdict(list)
        for row in rows:
            by_condition[str(row["condition"])].append(row)
        paired = {}
        for left, right in args.comparison:
            paired[f"{left}-{right}"] = paired_by_base(
                rows,
                left_condition=left,
                right_condition=right,
                metric="gated_correct",
                draws=args.draws,
                seed=args.seed,
            )
        report["models"][name] = {
            "conditions": {
                condition: {
                    "overall": _overall(selected),
                    "by_type": summarize_rows(selected, "reset_type"),
                    "by_operation": summarize_rows(selected, "operation"),
                    "invalid_reasons": invalid_reason_counts(selected),
                }
                for condition, selected in sorted(by_condition.items())
            },
            "paired": paired,
        }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "behavior_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / "BEHAVIOR_TABLE.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"suite": args.suite, "models": sorted(report["models"])}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--model", action="append", type=_parse_model, required=True)
    parser.add_argument("--comparison", action="append", type=_parse_comparison, default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20261209)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
