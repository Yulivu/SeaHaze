#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261122
BOOTSTRAP_SAMPLES = 1000


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _base_id(question_id: str) -> str:
    parts = question_id.split("-")
    return "-".join(parts[:2])


def _bootstrap_group_indexes(groups: list[list[Any]], seed: int) -> np.ndarray:
    if not groups:
        raise ValueError("At least one base segment is required")
    rng = np.random.default_rng(seed)
    return rng.integers(0, len(groups), size=(BOOTSTRAP_SAMPLES, len(groups)))


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values) if values else float("nan")


def _bootstrap_mean_grouped(groups: list[list[float]], seed: int = SEED) -> dict[str, float | int]:
    indexes = _bootstrap_group_indexes(groups, seed)
    point_values = [value for group in groups for value in group]
    draws = [
        _mean([value for group_index in sample for value in groups[int(group_index)]])
        for sample in indexes
    ]
    return {
        "n_groups": len(groups),
        "n_questions": len(point_values),
        "mean": _mean(point_values),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def _error_stats_grouped(
    groups: list[list[bool]],
    seed: int = SEED,
) -> dict[str, float | int]:
    indexes = _bootstrap_group_indexes(groups, seed)
    point = [value for group in groups for value in group]
    draws = []
    for sample in indexes:
        values = [value for group_index in sample for value in groups[int(group_index)]]
        draws.append(sum(values) / len(values))
    return {
        "n_groups": len(groups),
        "n_questions": len(point),
        "errors": int(sum(point)),
        "k_over_n": f"{sum(point)}/{len(point)}",
        "mean": sum(point) / len(point),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def _paired_error_difference_grouped(
    left: list[list[bool]],
    right: list[list[bool]],
    seed: int = SEED,
) -> dict[str, float | int]:
    if len(left) != len(right):
        raise ValueError("Paired group lists must have equal length")
    indexes = _bootstrap_group_indexes(left, seed)
    left_values = [value for group in left for value in group]
    right_values = [value for group in right for value in group]
    draws = []
    for sample in indexes:
        sampled_left = [value for index in sample for value in left[int(index)]]
        sampled_right = [value for index in sample for value in right[int(index)]]
        draws.append(_mean([float(value) for value in sampled_left]) - _mean([float(value) for value in sampled_right]))
    return {
        "n_groups": len(left),
        "n_questions": len(left_values),
        "mean": _mean([float(value) for value in left_values])
        - _mean([float(value) for value in right_values]),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def _ratio_of_sums_grouped(
    numerators: list[list[float]],
    denominators: list[list[float]],
    seed: int = SEED,
) -> dict[str, float | int]:
    if len(numerators) != len(denominators):
        raise ValueError("Paired group lists must have equal length")
    indexes = _bootstrap_group_indexes(numerators, seed)
    draws = []
    for sample in indexes:
        sampled_numerator = math.fsum(
            value for index in sample for value in numerators[int(index)]
        )
        sampled_denominator = math.fsum(
            value for index in sample for value in denominators[int(index)]
        )
        if sampled_denominator:
            draws.append(sampled_numerator / sampled_denominator)
    return {
        "n_groups": len(numerators),
        "mean": math.fsum(value for group in numerators for value in group)
        / math.fsum(value for group in denominators for value in group),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def _self_tests() -> dict[str, Any]:
    groups = 30
    a = [[True, True, True] for _ in range(groups)]
    b = [[False, False, False] for _ in range(groups)]
    known = _paired_error_difference_grouped(b, a)
    same = _paired_error_difference_grouped(a, a)
    return {
        "known_c1_b_minus_a": known,
        "known_c1_exact_minus_one": known["mean"] == -1.0
        and known["low"] == -1.0
        and known["high"] == -1.0,
        "identical_c1": same,
        "identical_c1_contains_zero": same["low"] <= 0 <= same["high"],
    }


def _group_values(
    rows: list[dict[str, Any]],
    value_fn,
) -> list[list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["_base_id"])].append(float(value_fn(row)))
    return [grouped[key] for key in sorted(grouped)]


def _group_bool(
    rows: list[dict[str, Any]],
    value_fn,
) -> list[list[bool]]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        grouped[str(row["_base_id"])].append(bool(value_fn(row)))
    return [grouped[key] for key in sorted(grouped)]


def _margin(row: dict[str, Any]) -> float:
    if "current_sum" in row and "stale_sum" in row:
        return float(row["current_sum"]) - float(row["stale_sum"])
    return float(row["margin"])


def _b3_values(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values = []
    for raw in rows:
        row = dict(raw)
        row["_base_id"] = row.get("base_question_id", row["question_id"])
        row["g_none"] = float(row["none_margin"])
        row["g_patch"] = float(row["patch_margin"])
        row["g_ctx"] = float(row["old_context_margin"])
        row["_delta_patch"] = row["g_patch"] - row["g_none"]
        row["_delta_ctx"] = row["g_ctx"] - row["g_none"]
        values.append(row)
    return values


def _summarize_b3_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "delta_patch": _bootstrap_mean_grouped(
            _group_values(rows, lambda row: row["_delta_patch"])
        ),
        "delta_context": _bootstrap_mean_grouped(
            _group_values(rows, lambda row: row["_delta_ctx"])
        ),
    }


def _trigger_matches(row: dict[str, Any], trigger: str) -> bool:
    value = str(row["trigger_variant"])
    return value == "original" if trigger == "original" else value.startswith("paraphrase-")


def _decision(
    name: str,
    definition: str,
    unit_direction: str,
    base_groups: int,
    questions: int,
    estimate: float,
    low: float,
    high: float,
    line: str,
    passed: bool,
) -> dict[str, Any]:
    return {
        "name": name,
        "definition": definition,
        "unit_direction": unit_direction,
        "base_groups": base_groups,
        "questions": questions,
        "estimate": estimate,
        "interval": [low, high],
        "line": line,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = args.project_data

    stage_a_summary = _read_json(data / "runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json")
    stage_a_rows = _read_csv(data / "runs/stage_a/batch1-stage-a-20261123-r3/stage_a_scores.csv")
    stage_a_inputs = _read_json(
        data / "runs/final_summary/batch1-addendum-20261124-r1/rule_stage_a_inputs.json"
    )
    rules_b3_rows = _b3_values(
        _read_csv(data / "runs/stage_b/batch1-b3-rules-20261124-r1/stage_b_rules_b3.csv")
    )
    rules_c_status = _read_csv(
        data / "runs/stage_c/batch1-c-rules-20261124-r2/stage_c_status.csv"
    )
    rules_c_recall = _read_csv(
        data / "runs/stage_c/batch1-c-rules-20261124-r2/stage_c_recall.csv"
    )
    for row in [*rules_c_status, *rules_c_recall]:
        row["_base_id"] = _base_id(row["question_id"])

    arrangements: dict[str, str] = {}
    for line in (data / "data/processed/p0b_questions.jsonl").read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if raw.get("source") == "ritual_rules":
            arrangements[raw["question_id"]] = raw["notes"]["arrangement"]

    decisions = []
    stage_a_errors: dict[str, Any] = {}
    for source, values in stage_a_summary["sources"].items():
        if source == "ritual_rules":
            continue
        effective = set(values["effective_ids"])
        rows = [
            {"_base_id": row["question_id"], "margin": _margin(row)}
            for row in stage_a_rows
            if row["source"] == source and row["variant"] == "full" and row["question_id"] in effective
        ]
        stats = _error_stats_grouped(_group_bool(rows, lambda row: row["margin"] <= 0))
        stage_a_errors[source] = stats
        decisions.append(
            _decision(
                f"A:{source}",
                "full-context stale bias rate",
                "rate; higher is worse",
                int(stats["n_groups"]),
                int(stats["n_questions"]),
                float(stats["mean"]),
                float(stats["low"]),
                float(stats["high"]),
                "effective >=20, rate >=0.15, low >=0.08",
                bool(
                    stats["n_questions"] >= 20
                    and stats["mean"] >= 0.15
                    and stats["low"] >= 0.08
                ),
            )
        )

    rule_a_errors: dict[str, Any] = {}
    for arrangement in ("hold", "modify", "withdraw"):
        rule_a_errors[arrangement] = {}
        base_ids = {
            question_id
            for question_id, name in arrangements.items()
            if name == arrangement
            and question_id in set(stage_a_summary["sources"]["ritual_rules"]["effective_ids"])
        }
        for variant in ("full", "ideal", "append"):
            rows = [
                {"_base_id": row["question_id"], "margin": _margin(row)}
                for row in stage_a_rows
                if row["source"] == "ritual_rules"
                and row["variant"] == variant
                and row["question_id"] in base_ids
            ]
            stats = _error_stats_grouped(_group_bool(rows, lambda row: row["margin"] <= 0))
            rule_a_errors[arrangement][variant] = stats
        for variant in ("last", "third"):
            rows = [
                {"_base_id": row["question_id"], "margin": float(row["margin"])}
                for row in stage_a_inputs["scores"]
                if row["arrangement"] == arrangement and row["variant"] == variant
            ]
            stats = _error_stats_grouped(_group_bool(rows, lambda row: row["margin"] <= 0))
            rule_a_errors[arrangement][variant] = stats
    ritual_full_rows = [
        {"_base_id": row["question_id"], "margin": _margin(row)}
        for row in stage_a_rows
        if row["source"] == "ritual_rules"
        and row["variant"] == "full"
        and row["question_id"] in set(stage_a_summary["sources"]["ritual_rules"]["effective_ids"])
    ]
    ritual_full = _error_stats_grouped(
        _group_bool(ritual_full_rows, lambda row: row["margin"] <= 0)
    )
    decisions.append(
        _decision(
            "A:ritual_rules",
            "full-context rule error rate",
            "rate; higher is worse",
            int(ritual_full["n_groups"]),
            int(ritual_full["n_questions"]),
            float(ritual_full["mean"]),
            float(ritual_full["low"]),
            float(ritual_full["high"]),
            "effective >=20, rate >=0.15, low >=0.08",
            bool(
                ritual_full["n_questions"] >= 20
                and ritual_full["mean"] >= 0.15
                and ritual_full["low"] >= 0.08
            ),
        )
    )

    b3_tables: dict[str, Any] = {}
    for reference_set in ("default", "demonstration"):
        b3_tables[reference_set] = {}
        for trigger in ("original", "paraphrase"):
            selected = [
                row
                for row in rules_b3_rows
                if row["reference_set"] == reference_set
                and (
                    row["trigger_variant"] == "original"
                    if trigger == "original"
                    else row["trigger_variant"].startswith("paraphrase-")
                )
            ]
            b3_tables[reference_set][trigger] = _summarize_b3_rows(selected)
    demonstration_paraphrase = b3_tables["demonstration"]["paraphrase"]
    b3_pass = (
        demonstration_paraphrase["delta_patch"]["mean"]
        >= 0.5 * demonstration_paraphrase["delta_context"]["mean"]
        and demonstration_paraphrase["delta_patch"]["low"] > 0
    )
    decisions.append(
        _decision(
            "B3:ritual demonstration paraphrase",
            "patch transfer versus context transfer under paraphrases",
            "summed log-probability nats; positive is toward current rule",
            int(demonstration_paraphrase["delta_patch"]["n_groups"]),
            int(demonstration_paraphrase["delta_patch"]["n_questions"]),
            float(demonstration_paraphrase["delta_patch"]["mean"]),
            float(demonstration_paraphrase["delta_patch"]["low"]),
            float(demonstration_paraphrase["delta_patch"]["high"]),
            "patch mean >= 0.5*context mean and patch low > 0",
            bool(b3_pass),
        )
    )

    other_b3: dict[str, Any] = {}
    for source in ("knowledge_update_distractor", "knowledge_update_oracle", "pippa_state"):
        rows = _b3_values(
            _read_csv(data / f"runs/stage_b/batch1-b3-{source}-20261124-r1/stage_b_scores.csv")
        )
        for row in rows:
            row["_base_id"] = row["question_id"]
        patch_stats = _bootstrap_mean_grouped(_group_values(rows, lambda row: row["_delta_patch"]))
        context_stats = _bootstrap_mean_grouped(_group_values(rows, lambda row: row["_delta_ctx"]))
        passed = patch_stats["mean"] >= 0.5 * context_stats["mean"] and patch_stats["low"] > 0
        other_b3[source] = {
            "delta_patch": patch_stats,
            "delta_context": context_stats,
            "passed": passed,
        }
        decisions.append(
            _decision(
                f"B3:{source}",
                "patch transfer versus context transfer",
                "summed log-probability nats; positive is toward current answer",
                int(patch_stats["n_groups"]),
                int(patch_stats["n_questions"]),
                float(patch_stats["mean"]),
                float(patch_stats["low"]),
                float(patch_stats["high"]),
                "patch mean >= 0.5*context mean and patch low > 0",
                bool(passed),
            )
        )

    hold_patch_only_error: dict[str, Any] = {}
    hold_b3_tables: dict[str, Any] = {}
    all_b3_tables: dict[str, Any] = {}
    for reference_set in ("default", "demonstration"):
        hold_patch_only_error[reference_set] = {}
        hold_b3_tables[reference_set] = {}
        all_b3_tables[reference_set] = {}
        for trigger in ("original", "paraphrase"):
            hold_selected = [
                row
                for row in rules_b3_rows
                if row["reference_set"] == reference_set
                and row["arrangement"] == "hold"
                and _trigger_matches(row, trigger)
            ]
            all_selected = [
                row
                for row in rules_b3_rows
                if row["reference_set"] == reference_set and _trigger_matches(row, trigger)
            ]
            hold_patch_only_error[reference_set][trigger] = _error_stats_grouped(
                _group_bool(hold_selected, lambda row: row["g_patch"] <= 0)
            )
            hold_b3_tables[reference_set][trigger] = _summarize_b3_rows(hold_selected)
            all_b3_tables[reference_set][trigger] = (
                _summarize_b3_rows(all_selected)
                if len({row["base_question_id"] for row in all_selected}) == 55
                else {
                    "available": False,
                    "reason": "default reference set was run on hold segments only",
                }
            )

    c_errors: dict[str, Any] = {}
    c1_grouped = {}
    for arrangement in ("modify", "withdraw"):
        selected = [
            row for row in rules_c_status if arrangements[_base_id(row["question_id"])] == arrangement
        ]
        c_errors[arrangement] = {}
        for method in ("a", "b", "c", "d"):
            c_errors[arrangement][method] = _error_stats_grouped(
                _group_bool(selected, lambda row, method=method: float(row[f"{method}_margin"]) <= 0)
            )
        c1_grouped[arrangement] = _paired_error_difference_grouped(
            _group_bool(selected, lambda row: float(row["b_margin"]) <= 0),
            _group_bool(selected, lambda row: float(row["a_margin"]) <= 0),
        )
    c1 = _paired_error_difference_grouped(
        _group_bool(rules_c_status, lambda row: float(row["b_margin"]) <= 0),
        _group_bool(rules_c_status, lambda row: float(row["a_margin"]) <= 0),
    )
    recall_groups: dict[str, tuple[list[float], list[float]]] = {}
    for arrangement in ("modify", "withdraw"):
        selected = [
            row for row in rules_c_recall if arrangements[_base_id(row["question_id"])] == arrangement
        ]
        recall_groups[arrangement] = (
            _group_values(selected, lambda row: float(row["patch_minus_window_sum"])),
            _group_values(selected, lambda row: float(row["full_minus_window_sum"])),
        )
    c2 = _ratio_of_sums_grouped(
        *_ref_group_pair(rules_c_recall, "patch_minus_window_sum", "full_minus_window_sum")
    )
    c1_pass = c1["high"] < 0
    c2_pass = c2["low"] > 0
    stage_d_eligible = bool(b3_pass and c1_pass and c2_pass)
    decisions.extend(
        [
            _decision(
                "C-1:ritual",
                "b error rate minus a error rate",
                "paired rate difference; negative favors b",
                int(c1["n_groups"]),
                int(c1["n_questions"]),
                float(c1["mean"]),
                float(c1["low"]),
                float(c1["high"]),
                "paired interval high < 0",
                bool(c1_pass),
            ),
            _decision(
                "C-2:ritual",
                "sum(l_b-l_c)/sum(l_a-l_c)",
                "recovery ratio; positive means old content recovered",
                int(c2["n_groups"]),
                int(sum(len(group) for group in recall_groups["modify"][0]))
                + int(sum(len(group) for group in recall_groups["withdraw"][0])),
                float(c2["mean"]),
                float(c2["low"]),
                float(c2["high"]),
                "ratio interval low > 0",
                bool(c2_pass),
            ),
        ]
    )

    pippa_c_result = None
    pippa_c_dir = data / "runs/stage_c/batch1-c-pippa-20261124-r1"
    pippa_c_status_path = pippa_c_dir / "stage_c_status.csv"
    pippa_c_recall_path = pippa_c_dir / "stage_c_recall.csv"
    if pippa_c_status_path.exists() and pippa_c_recall_path.exists():
        pippa_c_status = _read_csv(pippa_c_status_path)
        pippa_c_recall = _read_csv(pippa_c_recall_path)
        for row in [*pippa_c_status, *pippa_c_recall]:
            row["_base_id"] = row["question_id"]
        pippa_c1 = _paired_error_difference_grouped(
            _group_bool(pippa_c_status, lambda row: float(row["b_margin"]) <= 0),
            _group_bool(pippa_c_status, lambda row: float(row["a_margin"]) <= 0),
        )
        pippa_c2 = _ratio_of_sums_grouped(
            *_ref_group_pair(
                pippa_c_recall,
                "patch_minus_window_sum",
                "full_minus_window_sum",
            )
        )
        pippa_c_result = {
            "C-1": pippa_c1,
            "C-2": pippa_c2,
            "passed": bool(pippa_c1["high"] < 0 and pippa_c2["low"] > 0),
        }
        decisions.extend(
            [
                _decision(
                    "C-1:pippa_state",
                    "b error rate minus a error rate",
                    "paired rate difference; negative favors b",
                    int(pippa_c1["n_groups"]),
                    int(pippa_c1["n_questions"]),
                    float(pippa_c1["mean"]),
                    float(pippa_c1["low"]),
                    float(pippa_c1["high"]),
                    "paired interval high < 0",
                    bool(pippa_c1["high"] < 0),
                ),
                _decision(
                    "C-2:pippa_state",
                    "sum(l_b-l_c)/sum(l_a-l_c)",
                    "recovery ratio; positive means old content recovered",
                    int(pippa_c2["n_groups"]),
                    len(pippa_c_recall),
                    float(pippa_c2["mean"]),
                    float(pippa_c2["low"]),
                    float(pippa_c2["high"]),
                    "ratio interval low > 0",
                    bool(pippa_c2["low"] > 0),
                ),
            ]
        )

    hold_rows = [row for row in rules_b3_rows if row["arrangement"] == "hold"]
    invariance = {}
    for trigger in ("original", "paraphrase"):
        by_reference = {}
        for reference_set in ("default", "demonstration"):
            selected = [
                row
                for row in hold_rows
                if row["reference_set"] == reference_set
                and (
                    row["trigger_variant"] == "original"
                    if trigger == "original"
                    else row["trigger_variant"].startswith("paraphrase-")
                )
            ]
            by_reference[reference_set] = {
                (row["base_question_id"], row["trigger_variant"]): row["_delta_ctx"]
                for row in selected
            }
        common = sorted(set(by_reference["default"]) & set(by_reference["demonstration"]))
        differences = [
            abs(by_reference["default"][key] - by_reference["demonstration"][key]) for key in common
        ]
        invariance[trigger] = {
            "common_rows": len(common),
            "max_abs_difference": max(differences) if differences else None,
            "exact": bool(differences and max(differences) == 0),
        }

    c1_weighted = (
        c1_grouped["modify"]["mean"] * c1_grouped["modify"]["n_questions"]
        + c1_grouped["withdraw"]["mean"] * c1_grouped["withdraw"]["n_questions"]
    ) / (c1_grouped["modify"]["n_questions"] + c1_grouped["withdraw"]["n_questions"])
    self_tests = _self_tests()
    self_tests["delta_ctx_reference_invariance"] = invariance
    consistency_path = data / (
        "runs/final_summary/batch1-independent-recompute-20261124-r1/"
        "rule_a_c_consistency.json"
    )
    if consistency_path.exists():
        consistency = _read_json(consistency_path)
        self_tests["cross_stage_full_context"] = {
            "testable": True,
            "rows": consistency["rows"],
            "max_absolute_difference": consistency["max_absolute_difference"],
            "all_within_1e_6": consistency["all_within_1e_6"],
        }
    else:
        self_tests["cross_stage_full_context"] = {
            "testable": False,
            "reason": "The dedicated A/C full-context consistency check has not run yet.",
        }
    self_tests["c1_weighted_sum"] = {
        "computed": c1_weighted,
        "overall": c1["mean"],
        "matches": abs(c1_weighted - c1["mean"]) < 1e-12,
    }

    old_summary = _read_json(
        data / "runs/final_summary/batch1-addendum-20261124-r1/final_summary.json"
    )
    discrepancies = [
        {
            "judgement": "Ritual B3",
            "old": old_summary["gates"]["ritual_b3"],
            "new": {
                "delta_patch": demonstration_paraphrase["delta_patch"],
                "delta_context": demonstration_paraphrase["delta_context"],
                "passed": bool(b3_pass),
            },
            "reason": (
                "The old table used none-patch/none-context; the taskbook requires "
                "patch-none/context-none, so the sign reverses."
            ),
        },
        {
            "judgement": "PIPPA B3",
            "old": old_summary["gates"]["pippa_b3"],
            "new": other_b3["pippa_state"],
            "reason": (
                "The old summary used none-patch. Recomputing patch-none shows the patch "
                "moved the preference away from the current answer."
            ),
        },
        {
            "judgement": "Ritual C overall",
            "old": old_summary["gates"]["ritual_c"],
            "new": {
                "C-1": c1,
                "C-2": c2,
                "passed": bool(c1_pass and c2_pass),
            },
            "reason": (
                "Old gate compared score margins and averaged per-question C-2 ratios; "
                "taskbook requires error-rate C-1 and ratio-of-sums C-2."
            ),
        },
        {
            "judgement": "Stage D eligibility",
            "old": old_summary["gates"]["stage_d"],
            "new": {
                "run": False,
                "eligible": stage_d_eligible,
                "reason": "B3, C-1, and C-2 must all pass.",
            },
            "reason": (
                "The old Stage D block inherited an incorrect C gate, while independent "
                "recomputation shows B3 itself fails in the taskbook direction."
            ),
        },
    ]

    output = {
        "run_commit": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "seed": SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_unit": "base conversation segment; all trigger paraphrases sampled together",
        "self_tests": self_tests,
        "rule_stage_a_errors": rule_a_errors,
        "stage_a_other_sources": stage_a_errors,
        "b3_tables": b3_tables,
        "hold_patch_only_error": hold_patch_only_error,
        "hold_b3_tables": hold_b3_tables,
        "all_b3_tables": all_b3_tables,
        "other_b3": other_b3,
        "rules_c_errors": c_errors,
        "rules_c1_by_arrangement": c1_grouped,
        "rules_c1": c1,
        "rules_c2": c2,
        "pippa_c": pippa_c_result,
        "stage_d_eligible": stage_d_eligible,
        "c2_sum_numerator": math.fsum(float(row["patch_minus_window_sum"]) for row in rules_c_recall),
        "c2_sum_denominator": math.fsum(float(row["full_minus_window_sum"]) for row in rules_c_recall),
        "counts": {
            "C1": dict(Counter(arrangements[_base_id(row["question_id"])] for row in rules_c_status)),
        },
        "decisions": decisions,
        "old_summary_discrepancies": discrepancies,
        "old_summary_conclusion_invalidated": (
            "Ritual B3 PASS and Ritual C FAIL are both invalidated; independent recompute "
            "gives B3 FAIL, C-1 PASS, C-2 PASS, and Stage D ineligible."
        ),
        "stage_d": {
            "run": False,
            "eligible": stage_d_eligible,
            "reason": "Ritual B3 failed after independent sign correction.",
            "supplement_5_run": False,
        },
        "artifacts": {
            "stage_a": str(data / "runs/stage_a/batch1-stage-a-20261123-r3"),
            "stage_a_input_supplement": str(
                data / "runs/final_summary/batch1-addendum-20261124-r1/rule_stage_a_inputs.json"
            ),
            "rules_b3": str(data / "runs/stage_b/batch1-b3-rules-20261124-r1"),
            "rules_c": str(data / "runs/stage_c/batch1-c-rules-20261124-r2"),
            "knowledge_update_distractor_b3": str(
                data / "runs/stage_b/batch1-b3-knowledge_update_distractor-20261124-r1"
            ),
            "knowledge_update_oracle_b3": str(
                data / "runs/stage_b/batch1-b3-knowledge_update_oracle-20261124-r1"
            ),
            "pippa_b3": str(data / "runs/stage_b/batch1-b3-pippa_state-20261124-r1"),
            "pippa_c": str(data / "runs/stage_c/batch1-c-pippa-20261124-r1"),
            "a_c_consistency": str(consistency_path),
        },
        "anomalies": [
            "Original B3 summaries used none-patch and none-context, reversing the taskbook sign.",
            "Original C-1 used margin differences instead of error-rate differences.",
            "Original C-2 averaged per-question ratios instead of ratio of token sums.",
            "PIPPA C required low-memory CPU offload and per-question persistence after shared-GPU OOMs.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "independent_recompute.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Independent Recompute",
        "",
        "| Judgement | Definition | Unit / direction | Segments / questions | Estimate | Interval | Line | Result |",
        "|---|---|---|---:|---:|---:|---|---:|",
    ]
    for item in decisions:
        lines.append(
            f"| {item['name']} | {item['definition']} | {item['unit_direction']} | "
            f"{item['base_groups']} / {item['questions']} | {item['estimate']:.6f} | "
            f"[{item['interval'][0]:.6f}, {item['interval'][1]:.6f}] | "
            f"{item['line']} | {'PASS' if item['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Differences from the old summary",
            "",
            "| Judgement | Old | New | Cause |",
            "|---|---|---|---|",
            f"| Ritual B3 | PASS | {'PASS' if b3_pass else 'FAIL'} | "
            "Old used none-patch; taskbook requires patch-none. The all-55-signal reverses. |",
            f"| PIPPA B3 | PASS | {'PASS' if other_b3['pippa_state']['passed'] else 'FAIL'} | "
            "Old used none-patch; patch-none shows movement away from the current answer. |",
            f"| Ritual C | FAIL | {'PASS' if c1_pass and c2_pass else 'FAIL'} | "
            "Old C-1 used margin differences and old C-2 averaged per-question ratios. |",
            f"| Stage D | Blocked by C | "
            f"{'Eligible' if stage_d_eligible else 'Ineligible'} | "
            "Old reason invalid; new reason is ritual B3 failure after correcting its sign. |",
            "",
            "## Rule Stage A reporting",
            "",
            "| Arrangement | n | full | last | third | ideal | append |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arrangement in ("hold", "modify", "withdraw"):
        values = rule_a_errors[arrangement]
        lines.append(
            f"| {arrangement} | {values['full']['n_questions']} | "
            + " | ".join(
                f"{values[variant]['mean']:.4f} "
                f"[{values[variant]['low']:.4f}, {values[variant]['high']:.4f}]"
                for variant in ("full", "last", "third", "ideal", "append")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## B3 reporting addendum",
            "",
            "Hold-only patch error (`g_patch <= 0`):",
            "",
            "| Reference set | Trigger | Errors | Rate | Interval |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for reference_set in ("default", "demonstration"):
        for trigger in ("original", "paraphrase"):
            value = hold_patch_only_error[reference_set][trigger]
            lines.append(
                f"| {reference_set} | {trigger} | {value['k_over_n']} | "
                f"{value['mean']:.4f} | [{value['low']:.4f}, {value['high']:.4f}] |"
            )
    lines.extend(
        [
            "",
            "B3 transfer on the common hold subset:",
            "",
            "| Reference set | Trigger | n | Δ_patch | Δ_ctx |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for reference_set in ("default", "demonstration"):
        for trigger in ("original", "paraphrase"):
            value = hold_b3_tables[reference_set][trigger]
            lines.append(
                f"| {reference_set} | {trigger} | {value['delta_patch']['n_questions']} | "
                f"{value['delta_patch']['mean']:.4f} "
                f"[{value['delta_patch']['low']:.4f}, {value['delta_patch']['high']:.4f}] | "
                f"{value['delta_context']['mean']:.4f} "
                f"[{value['delta_context']['low']:.4f}, {value['delta_context']['high']:.4f}] |"
            )
    lines.extend(
        [
            "",
            "All-55-segment B3 transfer is available for the demonstration set only because the "
            "default set was restricted to the 17 hold segments by the earlier shrink rule.",
            "",
            "| Reference set | Trigger | n | Δ_patch | Δ_ctx |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for trigger in ("original", "paraphrase"):
        value = all_b3_tables["demonstration"][trigger]
        lines.append(
            f"| demonstration | {trigger} | {value['delta_patch']['n_questions']} | "
            f"{value['delta_patch']['mean']:.4f} "
            f"[{value['delta_patch']['low']:.4f}, {value['delta_patch']['high']:.4f}] | "
            f"{value['delta_context']['mean']:.4f} "
            f"[{value['delta_context']['low']:.4f}, {value['delta_context']['high']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Self-tests",
            "",
            f"- Known C-1 answer test: `{self_tests['known_c1_exact_minus_one']}`",
            f"- Identical a/b contains zero: `{self_tests['identical_c1_contains_zero']}`",
            f"- Δ_ctx reference invariance: `{invariance}`",
            f"- Cross-stage A/C consistency: `{self_tests['cross_stage_full_context']}`",
            f"- C-1 weighted recomposition matches: `{self_tests['c1_weighted_sum']['matches']}`",
            "",
            "## Invalidated old conclusion",
            "",
            "The old `Ritual B3 PASS` and `Ritual C FAIL` conclusions are invalidated. "
            f"The independent taskbook-faithful recompute gives B3 pass `{b3_pass}`, "
            f"C-1 pass `{c1_pass}`, C-2 pass `{c2_pass}`, and Stage D eligible "
            f"`{stage_d_eligible}`.",
        ]
    )
    (args.output_dir / "INDEPENDENT_RECOMPUTE.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"decisions": decisions, "self_tests": self_tests}, indent=2, sort_keys=True))
    return 0


def _ref_group_pair(
    rows: list[dict[str, Any]],
    numerator_key: str,
    denominator_key: str,
) -> tuple[list[list[float]], list[list[float]]]:
    numerators: dict[str, list[float]] = defaultdict(list)
    denominators: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        key = str(row["_base_id"])
        numerators[key].append(float(row[numerator_key]))
        denominators[key].append(float(row[denominator_key]))
    keys = sorted(numerators)
    return [numerators[key] for key in keys], [denominators[key] for key in keys]


if __name__ == "__main__":
    raise SystemExit(main())
