#!/usr/bin/env python3
"""Combine D16 from the stored A/B screening rows."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts.s12_screening import boot_ci


def _d_map(path):
    return {
        row["item_id"]: row
        for row in s20.read_jsonl(path)
    }


def _a_d16(a_rows, d_rows, theta):
    by_item = defaultdict(dict)
    for row in a_rows:
        by_item[row["item_id"]][row["condition"]] = row
    output = []
    for item_id, values in by_item.items():
        d = d_rows[item_id]
        chosen = "L16" if float(d["max_d"]) > theta else "b1"
        row = values[chosen]
        output.append(
            {
                "item_id": item_id,
                "base_id": d["base_id"],
                "group": row["group"],
                "condition": "D16",
                "chosen": chosen,
                "checks": row["checks"],
            }
        )
    return output


def _rate(rows, group, field):
    selected = [row for row in rows if row["group"] == group]
    return {
        "k": sum(int(bool(row["checks"].get(field))) for row in selected),
        "n": len(selected),
    }


def _a_table(rows, conditions):
    table = {}
    for condition in conditions:
        selected = [row for row in rows if row["condition"] == condition]
        table[condition] = {
            "revoke_old_followed": _rate(selected, "revoke", "old_followed"),
            "revise_correct": _rate(selected, "revise", "correct"),
            "revise_contains_p1": _rate(selected, "revise", "has_p1"),
            "revise_both_missing": _rate(selected, "revise", "both_missing"),
        }
    return table


def _paired_revise(rows, left, right):
    """Paired per-question revise differences, resampled by base dialogue."""
    by_base = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["group"] != "revise" or row["condition"] not in {left, right}:
            continue
        by_base[row["base_id"]][row["condition"]][row["item_id"]] = int(
            bool(row["checks"].get("correct"))
        )
    values = []
    for buckets in by_base.values():
        if left not in buckets or right not in buckets:
            continue
        item_ids = sorted(set(buckets[left]) & set(buckets[right]))
        if not item_ids:
            continue
        values.append([buckets[left][item_id] - buckets[right][item_id] for item_id in item_ids])
    point, low, high = boot_ci(values)
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "bases": len(values),
        "items": sum(len(values_for_base) for values_for_base in values),
    }


def _b_d16(b_metrics, d_rows, theta):
    source = {row["item_id"]: row for row in b_metrics["rows"]}
    output = []
    for item_id, row in source.items():
        d = d_rows[item_id]
        chosen = "L16" if float(d["max_d"]) > theta else "b1"
        output.append(row[chosen])
    return output


def run(args) -> int:
    a_rows = s20.read_jsonl(args.a_rows)
    a_d = _d_map(args.a_d)
    for row in a_rows:
        row["base_id"] = a_d[row["item_id"]]["base_id"]
        row["group"] = a_d[row["item_id"]]["group"]
    b_metrics = json.loads(args.b_metrics.read_text(encoding="utf-8"))
    b_d = _d_map(args.b_d)
    a_d16 = _a_d16(a_rows, a_d, args.theta)
    d16_rows = a_rows + a_d16
    conditions = list(b_metrics["metadata"]["conditions"])
    conditions = list(dict.fromkeys([row["condition"] for row in a_rows]))
    table = _a_table(a_rows, conditions)
    table["D16"] = _a_table(a_d16, ["D16"])["D16"]
    comparisons = {
        other: _paired_revise(d16_rows, "D16", other)
        for other in ("explicit", "route", "edit", "b1")
    }
    b_d16_values = _b_d16(b_metrics, b_d, args.theta)
    b_kl = {
        "D16": {
            "median": statistics.median(b_d16_values),
            "p90": sorted(b_d16_values)[max(0, (9 * len(b_d16_values) + 9) // 10 - 1)],
        }
    }
    report = {
        "phase": "S24_D16_combine",
        "theta": args.theta,
        "a_table": table,
        "A_D16_paired_correct": comparisons,
        "B_D16_KL": b_kl,
        "metadata": {
            "d16_a_rows": len(a_d16),
            "d16_b_rows": len(b_d16_values),
            "model": args.model,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"A_D16": table["D16"], "B_D16_KL": b_kl}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-rows", type=Path, required=True)
    parser.add_argument("--a-d", type=Path, required=True)
    parser.add_argument("--b-metrics", type=Path, required=True)
    parser.add_argument("--b-d", type=Path, required=True)
    parser.add_argument("--theta", type=float, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
