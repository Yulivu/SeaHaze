#!/usr/bin/env python3
"""Analyze completed T-5.2 and rule portion of T-5.1 without conversation text."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = tuple(f"{family}|{loc}" for family in ("amp", "sub", "both", "ada") for loc in ("ideal", "det"))


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate(rows: list[dict], label: str) -> None:
    ids = [row["info"]["base_id"] for row in rows]
    if len(ids) != 60 or len(set(ids)) != 60 or any(len(r["points"]) != 1 for r in rows):
        raise ValueError(f"{label} must have 60 distinct bases and one point per base")


def folds(analysis: dict, ids: set[str]) -> tuple[dict[str, str], list[str]]:
    effective = sorted({base for group in analysis["full"]["groups"].values() for base in group})
    np.random.default_rng(20261122).shuffle(effective)
    result = {base: "a" if i % 2 == 0 else "b" for i, base in enumerate(effective)}
    excluded = sorted(ids - set(result))
    result.update({base: "a" if i % 2 == 0 else "b" for i, base in enumerate(excluded)})
    return result, excluded


def config(analysis: dict, arm: str, fold: str) -> str:
    param = analysis["methods"][arm]["folds"][fold]["selected"]["param"]
    values = param if isinstance(param, list) else [param]
    return "|".join([arm, *(str(float(value)) for value in values)])


def rates(rows: list[dict], select) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        point = row["points"][0]
        chosen = select(row)
        scores = point["scores"][chosen]
        margin = float(scores[0]) - float(scores[1])
        if not math.isfinite(margin):
            raise ValueError("non-finite margin")
        error = int(margin <= 0)
        grouped[point["arrangement"]].append(error)
        if point["arrangement"] in ("modify", "withdraw"):
            grouped["modify+withdraw"].append(error)
    result = {}
    for group, values in grouped.items():
        numbers = np.asarray(values)
        samples = np.random.default_rng(20261122).integers(0, len(numbers), (1000, len(numbers)))
        draws = numbers[samples].mean(axis=1)
        result[group] = {"errors": int(numbers.sum()), "n": len(numbers), "rate": float(numbers.mean()),
                         "interval": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]}
    return result


def detector_metrics(rows: list[dict]) -> dict:
    total = {"step1": [0, 0, 0], "step2": [0, 0, 0]}
    for row in rows:
        info = row["info"]
        for step, ideal, detected in (("step1", "ideal_upd", "det_upd"), ("step2", "ideal_old", "det_old")):
            truth = {tuple(ref) for ref in info[ideal]}
            prediction = {tuple(ref) for ref in info[detected]}
            total[step][0] += len(truth & prediction)
            total[step][1] += len(prediction)
            total[step][2] += len(truth)
    return {step: {"tp": tp, "predicted": pred, "truth": truth,
                   "precision": tp / pred if pred else None, "recall": tp / truth if truth else None}
            for step, (tp, pred, truth) in total.items()}


def ledger_accuracy(rows: list[dict]) -> dict:
    if len(rows) != 60 or len({r["base_id"] for r in rows}) != 60:
        raise ValueError("ledger records must contain 60 distinct bases")
    counts = defaultdict(lambda: defaultdict(int))
    for row in rows:
        ledger = row["ledger"].casefold()
        current = bool(row["current_answer"] and row["current_answer"].casefold() in ledger)
        stale_absent = not row["stale_answer"] or row["stale_answer"].casefold() not in ledger
        group = counts[row["arrangement"]]
        group["n"] += 1
        group["current_phrase_present"] += current
        group["stale_phrase_absent"] += stale_absent
        group["joint_current_present_and_stale_absent"] += current and stale_absent
    return {key: dict(values) for key, values in counts.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--natural", type=Path, required=True)
    parser.add_argument("--ledger-full", type=Path, required=True)
    parser.add_argument("--ledger-last8", type=Path, required=True)
    parser.add_argument("--ledgers", type=Path, required=True)
    parser.add_argument("--u-analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    natural, full, last8, ledgers = (read_rows(path) for path in
                                      (args.natural, args.ledger_full, args.ledger_last8, args.ledgers))
    for label, rows in (("natural", natural), ("ledger-full", full), ("ledger-last8", last8)):
        validate(rows, label)
    ids = {r["info"]["base_id"] for r in natural}
    if ids != {r["info"]["base_id"] for r in full} or ids != {r["info"]["base_id"] for r in last8}:
        raise ValueError("T run base IDs differ")
    if ids != {row["base_id"] for row in ledgers}:
        raise ValueError("T ledger base IDs differ")
    analysis = json.loads(args.u_analysis.read_text(encoding="utf-8"))
    assignment, excluded = folds(analysis, ids)
    result = {"natural": {"full": rates(natural, lambda _: "full"),
                          "fixed_ideal": rates(natural, lambda _: "ctx|fixed_ideal"),
                          "detection_per_base_union": detector_metrics(natural)},
              "ledger": {"full": rates(full, lambda _: "full"), "last8": rates(last8, lambda _: "full"),
                         "full_plus_fallback_amp_det_1": rates(full, lambda _: "amp|det|1.0"),
                         "copy_accuracy": ledger_accuracy(ledgers)},
              "bases_not_in_u_effective_folds": excluded,
              "notes": ["One paraphrase per base; grouped bootstrap 1000 draws, seed 20261122.",
                        "Detector old-message results are per-base unions; links are unavailable.",
                        "For withdrawal, neutral phrase presence need not indicate a correct ledger.",
                        "T-5.1 knowledge-update and recursive-summary controls are not included here."]}
    for arm in ARMS:
        result["natural"][arm] = rates(
            natural, lambda row, selected=arm: config(analysis, selected, assignment[row["info"]["base_id"]])
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
