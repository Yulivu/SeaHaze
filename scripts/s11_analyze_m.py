#!/usr/bin/env python3
"""Aggregate reduced-scope M only after the independent archive and M/U gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.s10_analyze_m import ARMS, PATTERN, bootstrap, config, fold_assignment, score_error, slope
from scripts.s11_m_gate import reduced_design, rows


def analyze(m_rows: list[dict], analysis: dict, gate: dict, expected_ids: list[str]) -> dict:
    if (gate.get("status") != "PASS" or gate.get("bases") != 240 or gate.get("m_u_matches") != 40
            or gate.get("fresh_checked_bases") != 5 or not 0 <= gate.get("fresh_max_abs", float("inf")) < 1e-2
            or not 0 <= gate.get("m_u_max_row_abs", float("inf")) < 1e-2
            or not 0 <= gate.get("m_u_max_margin_abs", float("inf")) < 1e-2
            or gate.get("m_u_error_label_flips") != 0):
        raise ValueError("M archive and self-check 5 gate missing or failed")
    ids = [row["info"]["base_id"] for row in m_rows]
    if ids != expected_ids or len(ids) != 240 or len(set(ids)) != 240:
        raise ValueError("M result IDs are incomplete or reordered")
    assignment = fold_assignment(analysis)
    bases = {PATTERN.fullmatch(identifier).group(1) for identifier in ids}
    if len(bases) != 40:
        raise ValueError("M base count mismatch")
    excluded = bases - set(assignment)
    for i, base in enumerate(sorted(excluded)):
        assignment[base] = "a" if i % 2 == 0 else "b"

    records = []
    for row in m_rows:
        identifier = row["info"]["base_id"]
        match = PATTERN.fullmatch(identifier)
        base, k, position = match.group(1), int(match.group(2)), int(match.group(3))
        if k not in (0, 6) or len(row["points"]) != 1:
            raise ValueError("invalid reduced M record")
        point = row["points"][0]
        record = {"base": base, "k": k, "position": position, "arrangement": point["arrangement"],
                  "full": score_error(point, "full")[0]}
        for arm in ARMS:
            param = analysis["methods"][arm]["folds"][assignment[base]]["selected"]["param"]
            record[arm] = score_error(point, config(arm, param))[0]
            record[f"gain|{arm}"] = record["full"] - record[arm]
        records.append(record)
    cells = {}
    for arrangement in ("modify", "withdraw"):
        for k in (0, 6):
            for position in (1, 2, 3):
                subset = [r for r in records if r["arrangement"] == arrangement and r["k"] == k
                          and r["position"] == position]
                if len(subset) != 20 or len({r["base"] for r in subset}) != 20:
                    raise ValueError("invalid reduced M cell")
                cells[f"{arrangement}|k{k}|p{position}"] = {
                    arm: bootstrap({r["base"]: [r[arm]] for r in subset}) for arm in ("full", *ARMS)
                }
    trends = {}
    for arrangement in ("all", "modify", "withdraw"):
        subset = [r for r in records if arrangement == "all" or r["arrangement"] == arrangement]
        trends[arrangement] = {arm: slope(subset, arm)
                               for arm in ("full", *ARMS, *(f"gain|{arm}" for arm in ARMS))}
    return {
        "status": "VALID_GATED_REDUCED_M", "k_levels": [0, 6], "n_bases": len(bases),
        "bases_outside_u_effective_folds": len(excluded), "m_u_gate": gate,
        "cells": cells, "slopes_log1p_k": trends,
        "notes": ["Two k levels only: slope is a 0-to-6 contrast on log1p(k), not evidence of linearity.",
                  "Intervals resample whole base dialogues 1000 times, seed 20261122.",
                  "Method parameters reuse the U held-out selection; never-trained bases assigned alternately."],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("run", "gate", "questions", "u-analysis", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    analysis = json.loads(args.u_analysis.read_text(encoding="utf-8"))
    expected = [q["question_id"] for q in reduced_design(rows(args.questions))]
    result = analyze(rows(args.run / "rules.jsonl"), analysis, gate, expected)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("[s11-m-analysis] VALID_GATED_REDUCED_M bases=40 cells=12")


if __name__ == "__main__":
    main()
