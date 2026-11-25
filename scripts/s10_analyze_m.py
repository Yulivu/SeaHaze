#!/usr/bin/env python3
"""Analyze a corrected, completed stage M with cluster bootstrap and validity checks."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261122
DRAWS = 1000
PATTERN = re.compile(r"^(.*)-m-k(0|2|6)-p(1|2|3)$")
ARMS = ("amp|ideal", "amp|det", "sub|ideal", "sub|det", "both|ideal", "both|det")


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def config(arm: str, parameter: object) -> str:
    values = parameter if isinstance(parameter, list) else [parameter]
    return "|".join([arm, *(str(float(value)) for value in values)])


def fold_assignment(analysis: dict) -> dict[str, str]:
    groups = analysis["full"]["groups"]
    ids = sorted({base for arr in groups.values() for base in arr})
    np.random.default_rng(SEED).shuffle(ids)
    return {base: "a" if index % 2 == 0 else "b" for index, base in enumerate(ids)}


def bootstrap(values: dict[str, list[float]]) -> dict:
    ids = sorted(values)
    if not ids:
        raise ValueError("empty bootstrap group")
    rng = np.random.default_rng(SEED)
    draws = []
    for sample in rng.integers(0, len(ids), size=(DRAWS, len(ids))):
        draws.append(float(np.mean([x for i in sample for x in values[ids[int(i)]]])))
    flat = [x for group in values.values() for x in group]
    return {
        "n_bases": len(ids),
        "n_points": len(flat),
        "sum": float(sum(flat)),
        "mean": float(np.mean(flat)),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def slope(points: list[dict], field: str) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for point in points:
        grouped[point["base"]].append(point)
    ids = sorted(grouped)
    if len(ids) < 2:
        raise ValueError("slope needs at least two bases")

    def fit(sample: list[str]) -> float:
        selected = [point for base in sample for point in grouped[base]]
        x = np.asarray([math.log1p(point["k"]) for point in selected])
        y = np.asarray([point[field] for point in selected])
        if np.ptp(x) == 0:
            raise ValueError("slope needs multiple k levels")
        return float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))

    rng = np.random.default_rng(SEED)
    estimates = [fit([ids[int(i)] for i in sample]) for sample in rng.integers(0, len(ids), (DRAWS, len(ids)))]
    return {"n_bases": len(ids), "n_points": len(points), "slope": fit(ids),
            "low": float(np.quantile(estimates, 0.025)), "high": float(np.quantile(estimates, 0.975))}


def score_error(point: dict, name: str) -> tuple[int, float]:
    scores = point["scores"][name]
    margin = float(scores[0]) - float(scores[1])
    if not math.isfinite(margin):
        raise ValueError(f"non-finite margin for {name}")
    return int(margin <= 0), margin


def validate_questions(questions: list[dict]) -> None:
    if len(questions) != 360:
        raise ValueError(f"expected 360 constructed M questions, found {len(questions)}")
    identifiers = set()
    for q in questions:
        identifier = q["question_id"]
        match = PATTERN.fullmatch(identifier)
        if not match or identifier in identifiers:
            raise ValueError(f"invalid or duplicate M question {identifier}")
        identifiers.add(identifier)
        k, pos = int(match.group(2)), int(match.group(3))
        notes = q["notes"]
        if notes["m_k"] != k or notes["m_position"] != pos:
            raise ValueError(f"cell label mismatch: {identifier}")
        sessions = q["old_sessions"] + q["new_sessions"]
        old = [i for i, x in enumerate(sessions[0]["messages"])
               if x["role"] == "user" and x["content"] == notes["event1"]]
        updates = [(s, i) for s, session in enumerate(sessions) for i, x in enumerate(session["messages"])
                   if x["role"] == "user" and x["content"] == notes["event3"]]
        demos = [[i for i, x in enumerate(sessions[s]["messages"])
                  if x["role"] == "user" and x["content"] == notes["trigger"]] for s in (0, 1)]
        if (len(old) != 1 or len(updates) != 1 or updates[0][0] != pos
                or any(len(group) != k // 2 for group in demos)
                or any(i < old[0] for i in demos[0])
                or (pos == 1 and any(i > updates[0][1] for i in demos[1]))):
            raise ValueError(f"invalid demonstration or update placement: {identifier}")


def analyze(original: list[dict], repaired: list[dict], u_rows: list[dict], analysis: dict) -> dict:
    indexed = {}
    for row in original:
        identifier = row["info"]["base_id"]
        if identifier in indexed:
            raise ValueError(f"duplicate original ID {identifier}")
        indexed[identifier] = row
    repaired_ids = set()
    for row in repaired:
        identifier = row["info"]["base_id"]
        match = PATTERN.fullmatch(identifier)
        if not match or match.group(3) != "1" or identifier in repaired_ids or identifier not in indexed:
            raise ValueError(f"invalid repair ID {identifier}")
        if not row["info"]["ideal_upd"]:
            raise ValueError(f"repair still missing ideal update: {identifier}")
        repaired_ids.add(identifier)
        indexed[identifier] = row
    if len(indexed) != 360 or len(repaired_ids) not in (0, 120):
        raise ValueError(f"incomplete data: {len(indexed)}/360 rows, {len(repaired_ids)} repairs")
    assignment = fold_assignment(analysis)
    m_bases = {PATTERN.fullmatch(identifier).group(1) for identifier in indexed if PATTERN.fullmatch(identifier)}
    excluded = m_bases - set(assignment)
    # These bases were not used to select U parameters, so either fold is held out for them.
    for i, base in enumerate(sorted(excluded)):
        assignment[base] = "a" if i % 2 == 0 else "b"
    u = {row["info"]["base_id"]: row for row in u_rows}
    records = []
    margins = []
    flips = 0
    for identifier, row in sorted(indexed.items()):
        match = PATTERN.fullmatch(identifier)
        if not match or len(row["points"]) != 1:
            raise ValueError(f"bad stage M record: {identifier}")
        base, k, pos = match.group(1), int(match.group(2)), int(match.group(3))
        if len(row["info"]["ideal_upd"]) != 1 or row["info"]["ideal_upd"][0][0] != pos:
            raise ValueError(f"missing or incorrect ideal update: {identifier}")
        point = row["points"][0]
        full_error, full_margin = score_error(point, "full")
        if k == 0 and pos == 2 and base in u:
            up = next((p for p in u[base]["points"] if p.get("variant") == point.get("variant")), None)
            if up is not None:
                u_error, u_margin = score_error(up, "full")
                margins.append(abs(full_margin - u_margin))
                flips += full_error != u_error
        record = {"base": base, "k": k, "position": pos, "arrangement": point["arrangement"], "full": full_error}
        for arm in ARMS:
            parameter = analysis["methods"][arm]["folds"][assignment[base]]["selected"]["param"]
            error, _ = score_error(point, config(arm, parameter))
            record[arm] = error
            record[f"gain|{arm}"] = full_error - error
        records.append(record)
    if not margins:
        raise ValueError("no matched M/U self-check points")
    cells = {}
    for arrangement in ("modify", "withdraw"):
        for k in (0, 2, 6):
            for position in (1, 2, 3):
                subset = [r for r in records if r["arrangement"] == arrangement and r["k"] == k
                          and r["position"] == position]
                if not subset:
                    raise ValueError(f"empty cell {arrangement} {k} {position}")
                cells[f"{arrangement}|k{k}|p{position}"] = {}
                for arm in ("full", *ARMS):
                    cells[f"{arrangement}|k{k}|p{position}"][arm] = bootstrap(
                        {r["base"]: [r[arm]] for r in subset}
                    )
    trends = {}
    for arm in ("full", *ARMS, *(f"gain|{arm}" for arm in ARMS)):
        trends[arm] = slope(records, arm)
    check = {"matched": len(margins), "max_abs_margin_difference": max(margins),
             "differences_over_0.01": sum(x > 0.01 for x in margins), "error_label_flips": flips}
    check["pass"] = check["differences_over_0.01"] == 0 and flips == 0
    return {
        "status": "VALID" if check["pass"] else "INVALID_M_U_SELF_CHECK",
        "self_check_k0_p2": check,
        "notes": ["Intervals bootstrap whole base dialogues 1000 times, seed 20261122.",
                  "OOF parameters reuse the U held-out fold for each effective base.",
                  "Bases outside U effective folds were never used to select parameters; assigned alternately."],
        "bases_not_in_u_effective_folds": sorted(excluded),
        "repaired_session2_rows": len(repaired_ids),
        "cells": cells,
        "slopes_log1p_k": trends,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--repaired", type=Path, default=None)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--u-rules", type=Path, required=True)
    parser.add_argument("--u-analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    validate_questions(rows(args.questions))
    result = analyze(rows(args.original), rows(args.repaired) if args.repaired else [], rows(args.u_rules),
                     json.loads(args.u_analysis.read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite analysis: {args.out}")
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "self_check": result["self_check_k0_p2"],
                      "output": str(args.out)}))


if __name__ == "__main__":
    main()
