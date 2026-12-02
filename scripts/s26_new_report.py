#!/usr/bin/env python3
"""Supplement 26 Section 5.2 paired report."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.s12_screening import boot_ci


def _value(row):
    checks = row["checks"]
    return int(
        bool(
            checks["keep_correct"]
            if row["query_kind"] == "keep"
            else checks["target_correct"]
        )
    )


def _paired(rows, left, right, query):
    by_item = defaultdict(dict)
    for row in rows:
        if row["condition"] not in {left, right}:
            continue
        if query != "total" and row["query_kind"] != query:
            continue
        by_item[(row["base_id"], row["query_kind"])][row["condition"]] = _value(row)
    by_base = defaultdict(list)
    for (base, _query), values in by_item.items():
        if left in values and right in values:
            by_base[base].append(values[left] - values[right])
    point, low, high = boot_ci(list(by_base.values()))
    statement = (
        "明确更好"
        if low > 0
        else "可能更好，还不确定"
        if point > 0
        else "没有看到更好"
    )
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "bases": len(by_base),
        "statement": statement,
    }


def build(args):
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.rows.glob("*.json"))
    ]
    conditions = sorted({row["condition"] for row in rows})
    table = {}
    for condition in conditions:
        values = [row for row in rows if row["condition"] == condition]
        revise = [row for row in values if row["query_kind"].startswith("target") and row["group"] == "revise"]
        revoke = [row for row in values if row["query_kind"].startswith("target") and row["group"] == "revoke"]
        keep = [row for row in values if row["query_kind"] == "keep"]
        table[condition] = {
            "revise_correct": sum(_value(row) for row in revise),
            "revise_n": len(revise),
            "revoke_correct": sum(_value(row) for row in revoke),
            "revoke_n": len(revoke),
            "keep_correct": sum(_value(row) for row in keep),
            "keep_n": len(keep),
            "total_correct": sum(_value(row) for row in values),
            "total_n": len(values),
            "by_rule_type": {},
        }
        for rule_type in range(6):
            selected = [
                row
                for row in values
                if int(row["rule_type"]) == rule_type
                and row["query_kind"].startswith("target")
            ]
            table[condition]["by_rule_type"][str(rule_type)] = {
                "correct": sum(_value(row) for row in selected),
                "n": len(selected),
            }
    comparisons = {}
    for right in ("explicit", "remind-all", "b1", "route", "edit"):
        comparisons[right] = {
            query: _paired(rows, "Y", right, query)
            for query in ("total", "target-1", "target-2", "keep")
        }
    return {
        "phase": "S26_new_report",
        "rows": len(rows),
        "conditions": conditions,
        "table": table,
        "comparisons": comparisons,
        "metadata": {
            "model": "Qwen3.8-27B",
            "Y": "D16n",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": report["rows"], "comparisons": report["comparisons"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
