#!/usr/bin/env python3
"""Gated, aggregate-only knowledge-update parameter and control reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from scripts.s10_analyze_u import (
    GRIDS,
    boot_fold_mean,
    boot_paired,
    boot_rate,
    config_name,
    detection_metrics,
    folds,
    load_points,
)

HISTORIES = {
    "lme_oracle": ("knowledge_update_oracle", "oracle", 31),
    "lme_distractor": ("knowledge_update_distractor", "s_with_short_distractors", 30),
}
CONTROL_NAMES = ("ctx|hint", "ctx|mark_ideal", "ctx|mark_det", "ctx|recall")


def arms() -> dict[str, list[str]]:
    result = {}
    for family, params in GRIDS.items():
        locations = ("ideal", "det", "recent") if family in ("amp", "ada") else ("ideal", "det")
        for loc in locations:
            result[f"{family}|{loc}"] = [config_name(family, loc, param) for param in params]
    return result


def fixed_names() -> list[str]:
    return ["full", *(name for configs in arms().values() for name in configs),
            *(f"cad|none|{float(beta)}" for beta in GRIDS["amp"]), *CONTROL_NAMES]


def groups_for(points: list[dict[str, Any]], name: str) -> dict[str, list[int]]:
    groups = {}
    for point in points:
        base = point["base_id"]
        scores = point["scores"].get(name)
        if (base in groups or not isinstance(scores, list) or len(scores) != 2
                or any(not math.isfinite(float(value)) for value in scores)):
            raise ValueError(f"invalid, missing or duplicate scoring point for {name}")
        groups[base] = [int(float(scores[0]) - float(scores[1]) <= 0)]
    if len(groups) < 2:
        raise ValueError("two-fold reporting requires at least two bases")
    return groups


def with_count(rate: dict[str, Any], groups: dict[str, list[int]]) -> dict[str, Any]:
    return {**rate, "errors": sum(sum(values) for values in groups.values())}


def finite_detection(infos: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result = detection_metrics(infos)
    for item in result.values():
        for key in ("precision", "recall"):
            if not math.isfinite(item[key]):
                item[key] = None
    return result


def summarize(points: list[dict[str, Any]], infos: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if len(points) != len(infos) or {p["base_id"] for p in points} != set(infos):
        raise ValueError("points do not match detector metadata")
    assignment = folds([p["base_id"] for p in points])
    groups = {name: groups_for(points, name) for name in fixed_names()}
    full = groups["full"]
    fixed = {}
    for name, values in groups.items():
        fixed[name] = {
            "pooled": with_count(boot_rate(values), values),
            "equal_fold": with_count(boot_fold_mean(values, assignment), values),
            "paired_minus_full": boot_paired(values, full),
        }
    selected = {}
    for arm, configs in arms().items():
        in_sample = min(configs, key=lambda name: (sum(sum(v) for v in groups[name].values()), name))
        held_groups = {}
        chosen = {}
        for held in ("a", "b"):
            train_ids = [base for base in assignment if assignment[base] != held]
            test_ids = [base for base in assignment if assignment[base] == held]
            best = min(configs, key=lambda name: (sum(groups[name][base][0] for base in train_ids), name))
            chosen[held] = {"config": best, "train_bases": len(train_ids), "held_out_bases": len(test_ids)}
            held_groups.update({base: groups[best][base] for base in test_ids})
        selected[arm] = {
            "in_sample_config": in_sample,
            "in_sample_is_test_set_selected": True,
            "in_sample_rate": fixed[in_sample]["pooled"],
            "in_sample_paired_minus_full": fixed[in_sample]["paired_minus_full"],
            "folds": chosen,
            "oof_rate": with_count(boot_fold_mean(held_groups, assignment), held_groups),
            "oof_paired_minus_full": boot_fold_mean(held_groups, assignment, full),
        }
    return {
        "bases": len(points), "fixed_configs": fixed, "selected_by_arm": selected,
        "detection": finite_detection(infos),
        "intervals": "95% base-cluster bootstrap; OOF resampled within fold, conditional on selected parameters",
        "fixed_persona_controls": "NOT_APPLICABLE_RULES_ONLY",
    }


def gated_input(run: Path, gate_path: Path, source: str, summary: dict[str, Any]) -> tuple[list, dict]:
    canonical, history, count = HISTORIES[source]
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if (gate.get("status") != "PASS" or gate.get("source") != source or gate.get("bases") != count
            or gate.get("fresh_checked_bases") != 5 or not 0 <= gate.get("fresh_max_abs", float("inf")) < 1e-2):
        raise ValueError("knowledge archive gate missing or failed")
    raw = (run / f"{source}.jsonl").read_bytes()
    if not raw or not raw.endswith(b"\n") or len(raw.splitlines()) != count:
        raise ValueError("knowledge input is incomplete")
    points, infos = load_points(run / f"{source}.jsonl", "original")
    expected = summary["sources"][canonical]["effective_ids"]
    if (len(expected) != count or len(set(expected)) != count or set(infos) != set(expected)
            or len(points) != count or any(p.get("source") != canonical or p.get("history") != history
                                           or p.get("arrangement") != "stale" for p in points)):
        raise ValueError("knowledge data does not match the complete stage-A effective set")
    return points, infos


def main() -> None:
    parser = argparse.ArgumentParser()
    for source in HISTORIES:
        parser.add_argument(f"--{source.replace('_', '-')}-run", type=Path, required=True)
        parser.add_argument(f"--{source.replace('_', '-')}-gate", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    result = {"histories": {}, "decision": "NOT_COMPUTED_USE_GATED_U2"}
    for source in HISTORIES:
        points, infos = gated_input(getattr(args, f"{source}_run"), getattr(args, f"{source}_gate"), source, summary)
        result["histories"][HISTORIES[source][1]] = summarize(points, infos)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("[knowledge-report] complete histories=2 bases=61")


if __name__ == "__main__":
    main()
