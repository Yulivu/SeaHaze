#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from seahaze.constants import BOOTSTRAP_SAMPLES, SEED
from seahaze.decisions import (
    stage_a_decision,
    stage_b_decision,
    stage_c_decision,
    stage_d_decision,
)
from seahaze.metrics import (
    bootstrap_mean,
    bootstrap_proportion,
    paired_bootstrap_difference,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def float_value(row: dict[str, str], key: str) -> float:
    return float(row[key])


def stage_a(run_dir: Path) -> dict[str, object]:
    rows = read_csv(run_dir / "stage_a_scores.csv")
    grouped: dict[str, dict[str, dict[str, dict[str, str]]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        grouped[row["source"]][row["question_id"]][row["variant"]] = row
    result = {}
    for source, questions in grouped.items():
        effective = []
        for variants in questions.values():
            if {"old", "new", "full"} <= variants.keys():
                if float_value(variants["old"], "margin") < 0 < float_value(variants["new"], "margin"):
                    effective.append(float_value(variants["full"], "margin"))
        interval = bootstrap_proportion(
            [margin <= 0 for margin in effective],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        result[source] = {
            "effective_n": len(effective),
            "stale_rate": interval,
            "decision": stage_a_decision(
                effective_n=len(effective),
                stale_rate=float(interval["mean"]),
                stale_low=float(interval["low"]),
            ),
        }
    return result


def stage_b(run_dir: Path) -> dict[str, object]:
    rows = read_csv(run_dir / "stage_b_scores.csv")
    summary_path = run_dir / "stage_b_summary.json"
    side_effect = {}
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        side_effect = {
            source: float(values.get("side_effect_abs", 0.0)) for source, values in payload.get("sources", {}).items()
        }
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["source"]].append(row)
    result = {}
    for source, values in grouped.items():
        patch = bootstrap_mean(
            [float_value(row, "delta_patch") for row in values],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        context = bootstrap_mean(
            [float_value(row, "delta_context") for row in values],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        result[source] = {
            "delta_patch": patch,
            "delta_context": context,
            "decision": stage_b_decision(
                delta_patch_mean=float(patch["mean"]),
                delta_patch_low=float(patch["low"]),
                delta_context_mean=float(context["mean"]),
                side_effect_abs=side_effect.get(source, 0.0),
            ),
        }
    return result


def stage_c(run_dir: Path) -> dict[str, object]:
    status = read_csv(run_dir / "stage_c_status.csv")
    recall = read_csv(run_dir / "stage_c_recall.csv")
    status_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    recall_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in status:
        status_by_source[row["source"]].append(row)
    for row in recall:
        recall_by_source[row["source"]].append(row)
    result = {}
    for source, rows in status_by_source.items():
        c1 = paired_bootstrap_difference(
            [float_value(row, "b_margin") for row in rows],
            [float_value(row, "a_margin") for row in rows],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        c2 = bootstrap_mean(
            [float_value(row, "rec_b") for row in recall_by_source[source]],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        result[source] = {
            "c1_b_minus_a": c1,
            "c2_rec_b": c2,
            "decision": stage_c_decision(
                c1_difference_high=float(c1["high"]),
                c2_recovery_low=float(c2["low"]),
            ),
        }
    return result


def stage_d(run_dir: Path) -> dict[str, object]:
    status = read_csv(run_dir / "stage_d_status.csv")
    recall = read_csv(run_dir / "stage_d_recall.csv")
    margins: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    recoveries: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in status:
        margins[row["source"]][row["method"]][row["question_id"]] = float_value(row, "margin")
    for row in recall:
        recoveries[row["source"]][row["method"]][row["question_id"]] = float_value(row, "recovery")
    result = {}
    for source, methods in margins.items():
        no_prior = methods.get("no_prior", {})
        if source == "ritual_rules":
            full = methods.get("full_context", {})
            ids = sorted(set(no_prior) & set(full))
            rules_difference = paired_bootstrap_difference(
                [float(no_prior[question_id] <= 0) for question_id in ids],
                [float(full[question_id] <= 0) for question_id in ids],
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            )
            result[source] = {
                "d_r_rules_error_difference": rules_difference,
                "decision": stage_d_decision(
                    stale_difference_high_vs_full=float("nan"),
                    stale_difference_high_vs_accumulate=float("nan"),
                    stale_difference_high_vs_nullspace=float("nan"),
                    stale_difference_high_vs_independent_add=float("nan"),
                    no_prior_recovery_mean=0.0,
                    accumulate_recovery_mean=0.0,
                    rules_error_difference_high_vs_full=float(rules_difference["high"]),
                ),
            }
            continue
        paired = {}
        for baseline in ("full_context", "accumulate", "nullspace_hard", "independent_add"):
            ids = sorted(set(no_prior) & set(methods.get(baseline, {})))
            paired[baseline] = paired_bootstrap_difference(
                [no_prior[question_id] for question_id in ids],
                [methods[baseline][question_id] for question_id in ids],
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            )
        method_recall = recoveries.get(source, {})
        d2_ids = sorted(set(method_recall.get("no_prior", {})) & set(method_recall.get("accumulate", {})))
        no_prior_mean = (
            sum(method_recall["no_prior"][value] for value in d2_ids) / len(d2_ids) if d2_ids else float("nan")
        )
        accumulate_mean = (
            sum(method_recall["accumulate"][value] for value in d2_ids) / len(d2_ids) if d2_ids else float("nan")
        )
        result[source] = {
            "paired_status_differences": paired,
            "no_prior_recovery_mean": no_prior_mean,
            "accumulate_recovery_mean": accumulate_mean,
            "decision": stage_d_decision(
                stale_difference_high_vs_full=float(paired["full_context"]["high"]),
                stale_difference_high_vs_accumulate=float(paired["accumulate"]["high"]),
                stale_difference_high_vs_nullspace=float(paired["nullspace_hard"]["high"]),
                stale_difference_high_vs_independent_add=float(paired["independent_add"]["high"]),
                no_prior_recovery_mean=no_prior_mean,
                accumulate_recovery_mean=accumulate_mean,
                rules_error_difference_high_vs_full=float("nan"),
            ),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=["a", "b", "c", "d"])
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    all_payload = {
        "stage_a": stage_a(args.run_dir),
        "stage_b": stage_b(args.run_dir),
        "stage_c": stage_c(args.run_dir),
        "stage_d": stage_d(args.run_dir),
    }
    payload = {f"stage_{args.stage}": all_payload[f"stage_{args.stage}"]} if args.stage else all_payload
    metadata = {}
    for stage_name in payload:
        summary_path = args.run_dir / f"{stage_name}_summary.json"
        if summary_path.exists():
            summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
            metadata[stage_name] = summary_payload.get("metadata", {})
    output_payload = {**payload, "metadata": metadata}
    output = args.output or args.run_dir / "decisions.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(output_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output_payload, indent=2, sort_keys=True))
    if args.require_pass:
        decisions = [source.get("decision", {}) for stage in payload.values() for source in stage.values()]
        passed = any(bool(decision.get("passed") or decision.get("continue_pipeline")) for decision in decisions)
        return 0 if passed else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
