#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from seahaze.constants import BOOTSTRAP_SAMPLES, SEED
from seahaze.metrics import bootstrap_mean, bootstrap_proportion
from seahaze.text import write_json


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _base_question_id(variant_id: str) -> str:
    return "-".join(variant_id.split("-")[:2])


def _question_arrangements(path: Path) -> dict[str, str]:
    values = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            if raw.get("source") == "ritual_rules":
                values[str(raw["question_id"])] = str(raw["notes"]["arrangement"])
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b3-csv", type=Path, required=True)
    parser.add_argument("--c-status", type=Path, required=True)
    parser.add_argument("--c-recall", type=Path, required=True)
    parser.add_argument("--c-summary", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    b3_rows = _read_csv(args.b3_csv)
    b3_default: dict[str, dict[str, dict[str, float | int]]] = {}
    for kind, predicate in (
        ("original", lambda value: value == "original"),
        ("paraphrase", lambda value: value.startswith("paraphrase-")),
    ):
        selected = [
            row
            for row in b3_rows
            if row["reference_set"] == "default" and predicate(row["trigger_variant"])
        ]
        b3_default[kind] = {
            "delta_patch": bootstrap_mean(
                [float(row["delta_patch"]) for row in selected],
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            ),
            "delta_context": bootstrap_mean(
                [float(row["delta_context"]) for row in selected],
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            ),
        }

    arrangements = _question_arrangements(args.prepared)
    by_arrangement_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in _read_csv(args.c_status):
        arrangement = arrangements[_base_question_id(row["question_id"])]
        for method in ("a", "b", "c", "d"):
            by_arrangement_method[arrangement][method].append(float(row[f"{method}_margin"]))
    c_errors = {
        arrangement: {
            method: bootstrap_proportion(
                [margin <= 0 for margin in by_arrangement_method[arrangement][method]],
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            )
            for method in ("a", "b", "c", "d")
        }
        for arrangement in ("modify", "withdraw")
    }

    recall_rows = _read_csv(args.c_recall)
    denominator_by_arrangement: dict[str, float] = defaultdict(float)
    for row in recall_rows:
        arrangement = arrangements[_base_question_id(row["question_id"])]
        denominator_by_arrangement[arrangement] += float(row["full_minus_window_sum"])
    denominator = sum(float(row["full_minus_window_sum"]) for row in recall_rows)
    c_summary = json.loads(args.c_summary.read_text(encoding="utf-8"))
    c1 = c_summary["sources"]["ritual_rules"]["c1_b_minus_a"]

    stage_a = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    effective_by_arrangement = stage_a["sources"]["ritual_rules"]["effective_by_arrangement"]
    base_total = sum(effective_by_arrangement[name] for name in ("modify", "withdraw"))
    c_status_rows = _read_csv(args.c_status)
    c_status_count = len(c_status_rows)
    result = {
        "b3_default": b3_default,
        "c_error_by_arrangement_and_setting": c_errors,
        "c_counts": {
            "effective_base_by_arrangement": effective_by_arrangement,
            "paraphrases_per_base": 3,
            "eligible_base_total": base_total,
            "status_questions": c_status_count,
            "formula": "effective modify + effective withdraw base questions, each expanded to 3 paraphrases",
            "status_counts_by_arrangement": dict(
                Counter(arrangements[_base_question_id(row["question_id"])] for row in c_status_rows)
            ),
        },
        "c1_definition": {
            "formula": "paired bootstrap mean of b_margin - a_margin",
            "estimate_mean_nats": c1["mean"],
            "interval_nats": [c1["low"], c1["high"]],
            "highlighted_upper_bound_nats": 20.253479770167935,
            "direction": "positive means patch+new context (b) is less stale-biased than full context (a)",
            "unit": "summed token log-probability nats",
        },
        "c2_denominator": {
            "formula": "sum(full_minus_window_sum) = sum(l_a - l_c)",
            "total": denominator,
            "by_arrangement": dict(denominator_by_arrangement),
            "recall_rows": len(recall_rows),
        },
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
