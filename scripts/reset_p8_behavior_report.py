#!/usr/bin/env python3
"""Aggregate P8 cross-family or A4 behavior runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _metric, _score
from seahaze.reset.design import is_valid_type_operation
from seahaze.reset.metrics import paired_by_base

SUBSETS = {
    "all": lambda row: True,
    "measurable_v2": lambda row: row["reset_type"] in {"T1", "T3", "T4", "T6", "T8"},
    "clue": lambda row: row["reset_type"] in {"T1", "T2", "T7", "T8"},
    "universal": lambda row: row["reset_type"] in {"T3", "T4", "T6"},
    "r1": lambda row: int(row.get("r_count") or 0) == 1,
    "r_ge_4": lambda row: int(row.get("r_count") or 0) >= 4,
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_model(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def _paired(rows: list[dict], left: str, right: str) -> dict | None:
    return paired_by_base(
        rows,
        left_condition=left,
        right_condition=right,
        metric="gated_correct",
        draws=2_000,
        seed=20261209,
    )


def _interval(value: dict | None) -> str:
    if value is None:
        return "NA"
    return f"{value['mean']:.4f} [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"


def _fmt(value) -> str:
    return "NA" if value is None else f"{float(value):.4f}"


def _markdown(report: dict) -> str:
    lines = [
        "# P8 behavior results",
        "",
        f"Conditions: {', '.join(report['conditions'])}.",
        "",
    ]
    for model, values in report["models"].items():
        lines += [
            f"## {model}",
            "",
            f"Complete items: {values['complete_items']}/{report['items']}.",
            "",
            "| Condition | n | target | LVA | recurrence | keep | false revoke | cross use | composite | invalid |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for condition in report["conditions"]:
            metric = values["tables"]["all"].get(condition)
            if metric is None:
                continue
            lines.append(
                f"| {condition} | {metric['n']} | {_fmt(metric['target_score'])} | "
                f"{_fmt(metric['lva'])} | {_fmt(metric['recurrence_rate'])} | "
                f"{_fmt(metric['keep_rate'])} | {_fmt(metric['false_revoke_rate'])} | "
                f"{_fmt(metric['cross_use_rate'])} | {_fmt(metric['composite_score'])} | "
                f"{_fmt(metric['invalid_rate'])} |"
            )
        lines += [
            "",
            "| Pair | all target difference | measurable v2 |",
            "|---|---:|---:|",
        ]
        for pair in report["pairs"]:
            key = f"{pair[0]}-{pair[1]}"
            lines.append(
                f"| {key} | {_interval(values['paired']['all'].get(key))} | "
                f"{_interval(values['paired']['measurable_v2'].get(key))} |"
            )
        lines += [
            "",
            "| Subset | n | qwen-known reference target |",
            "|---|---:|---:|",
        ]
        for subset, metric in values["tables"].items():
            if not metric.get("none"):
                continue
            lines.append(
                f"| {subset} | {metric['none']['n']} | "
                f"{_fmt(metric['none']['target_score'])} |"
            )
        lines.append("")
    lines += [
        "Design-invalid type-operation cells are excluded.",
        "All intervals resample base dialogues.",
        "Positive paired differences favor the left condition.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    item_by_id = {str(item["item_id"]): item for item in items}
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    clues = _clue_phrases(table)
    conditions = tuple(args.conditions)
    pairs = [tuple(value.split(":", 1)) for value in args.pair]
    report = {
        "items": len(items),
        "conditions": list(conditions),
        "pairs": [list(value) for value in pairs],
        "models": {},
    }
    for model, path in args.model:
        keyed = {}
        for row in _read_jsonl(path):
            item = item_by_id.get(str(row["item_id"]))
            if item is None:
                continue
            if not is_valid_type_operation(
                str(item["reset_type"]),
                str(item["operation"]),
            ):
                continue
            keyed.setdefault((str(row["item_id"]), str(row["condition"])), row)
        complete_ids = {
            item_id
            for item_id, _condition in keyed
            if all((item_id, condition) in keyed for condition in conditions)
        }
        scored = [
            _score(item_by_id[item_id], {**keyed[(item_id, condition)], "condition": condition}, clues)
            for item_id in sorted(complete_ids)
            for condition in conditions
        ]
        tables = {}
        for subset, predicate in SUBSETS.items():
            selected = [row for row in scored if predicate(row)]
            tables[subset] = {
                condition: _metric(
                    [row for row in selected if row["condition"] == condition]
                )
                for condition in conditions
            }
        paired = {}
        for subset, predicate in SUBSETS.items():
            selected = [row for row in scored if predicate(row)]
            paired[subset] = {
                f"{left}-{right}": _paired(selected, left, right)
                for left, right in pairs
            }
        report["models"][model] = {
            "complete_items": len(complete_ids),
            "condition_counts": dict(sorted(Counter(row["condition"] for row in scored).items())),
            "tables": tables,
            "paired": paired,
        }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "p8_behavior_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "P8_BEHAVIOR_TABLE.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({name: value["complete_items"] for name, value in report["models"].items()}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--model", action="append", type=_parse_model, required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--pair", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
