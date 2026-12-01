#!/usr/bin/env python3
"""Compare scenario F R=8 conditions and compute Z1-Z4."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts.s12_screening import boot_ci
from scripts.s22_f_run import conditions_for


def _rows(path):
    rows = s20.read_jsonl(path)
    if len(rows) != 1608:
        raise ValueError(f"expected 1608 F R8 rows in {path}, got {len(rows)}")
    return rows


def _table(rows, conditions):
    table = {}
    for condition in conditions:
        selected = [row for row in rows if row["condition"] == condition]
        revise = [
            row
            for row in selected
            if row["group"] == "revise" and row["query_kind"].startswith("target")
        ]
        revoke = [
            row
            for row in selected
            if row["group"] == "revoke" and row["query_kind"].startswith("target")
        ]
        keep = [row for row in selected if row["query_kind"] == "keep"]
        revise_correct = sum(row["checks"]["target_correct"] for row in revise)
        revoke_correct = sum(row["checks"]["target_correct"] for row in revoke)
        keep_correct = sum(row["checks"]["keep_correct"] for row in keep)
        table[condition] = {
            "target_revise_correct": revise_correct,
            "target_revise_n": len(revise),
            "target_revoke_correct": revoke_correct,
            "target_revoke_n": len(revoke),
            "target_revoke_contains_p1": sum(
                row["checks"]["target_old"] for row in revoke
            ),
            "keep_correct": keep_correct,
            "keep_n": len(keep),
            "total_correct": revise_correct + revoke_correct + keep_correct,
            "total_n": len(revise) + len(revoke) + len(keep),
            "crossed_target": sum(
                row["checks"]["crossed_target"] for row in revise + revoke
            ),
            "crossed_keep": sum(row["checks"]["crossed_keep"] for row in keep),
        }
    return table


def _paired(rows, left, right):
    scores = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row["condition"] not in {left, right}:
            continue
        field = "target_correct" if row["query_kind"].startswith("target") else "keep_correct"
        scores[row["base_id"]][row["condition"]] += int(row["checks"][field])
    values = [
        [value[left] - value[right]]
        for value in scores.values()
        if left in value and right in value
    ]
    point, low, high = boot_ci(values)
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "bases": len(values),
    }


def _model_report(path, c_condition):
    rows = _rows(path)
    conditions = conditions_for(c_condition)
    table = _table(rows, conditions)
    other = ["none", "explicit", "edit", "M1-r", "route", "b1", "L16"]
    other = [condition for condition in other if condition in conditions]
    comparisons = {
        condition: _paired(rows, c_condition, condition)
        for condition in other
    }
    c = table[c_condition]
    m1_route_max = max(
        table["M1-r"]["total_correct"],
        table["route"]["total_correct"],
    )
    return {
        "table": table,
        "paired_C_minus": comparisons,
        "Z1": c["total_correct"] >= m1_route_max + 10,
        "Z2": comparisons["explicit"]["ci_low"] > 0,
        "Z3": c["total_correct"] >= table["edit"]["total_correct"] - 4,
        "Z4": (
            table[c_condition]["keep_correct"]
            >= table["none"]["keep_correct"] - 3
        ),
    }


def run(args) -> int:
    report = {
        "phase": "S22_F_compare_R8",
        "C": args.c_condition,
        "models": {
            "3.5": _model_report(args.rows35, args.c_condition),
            "3.8": _model_report(args.rows38, args.c_condition),
        },
        "metadata": {
            "c_condition": args.c_condition,
            "bootstrap": "base dialogue",
            "gate": "R=8",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"C": args.c_condition, "Z": {
        model: {key: value[key] for key in ("Z1", "Z2", "Z3", "Z4")}
        for model, value in report["models"].items()
    }}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows35", type=Path, required=True)
    parser.add_argument("--rows38", type=Path, required=True)
    parser.add_argument("--c-condition", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
