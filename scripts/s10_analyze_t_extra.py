#!/usr/bin/env python3
"""Aggregate T knowledge-update ledger and recursive-summary controls, without text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def result_ids(rows: list[dict]) -> set[str]:
    ids = [row["info"]["base_id"] for row in rows]
    if len(ids) != len(set(ids)) or any(len(row["points"]) != 1 for row in rows):
        raise ValueError("duplicate base or unexpected point count")
    return set(ids)


def rates(rows: list[dict], config: str, *, by_arrangement: bool) -> dict:
    groups: dict[str, list[int]] = {}
    for row in rows:
        point = row["points"][0]
        scores = np.asarray(point["scores"][config], dtype=float)
        if scores.shape != (2,) or not np.isfinite(scores).all():
            raise ValueError("invalid candidate scores")
        group = point["arrangement"] if by_arrangement else "stale"
        groups.setdefault(group, []).append(int(scores[0] - scores[1] <= 0))
    result = {}
    for group, values in groups.items():
        a = np.asarray(values)
        sample = np.random.default_rng(20261122).integers(0, len(a), (1000, len(a)))
        draws = a[sample].mean(axis=1)
        result[group] = {"n": len(a), "errors": int(a.sum()), "rate": float(a.mean()),
                         "interval": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]}
    return result


def analyze(rules: list[dict], full: list[dict], last8: list[dict], summary: list[dict],
            ledgers: list[dict], expected_rules: set[str], expected_ku: set[str]) -> dict:
    if not expected_ku or result_ids(rules) != expected_rules or len(expected_rules) != 60:
        raise ValueError("rule summary IDs or effective oracle IDs incomplete")
    if any(result_ids(rows) != expected_ku for rows in (full, last8, summary)):
        raise ValueError("knowledge-update result IDs differ from stage-A effective IDs")
    ids = [row["base_id"] for row in ledgers]
    if len(ids) != len(set(ids)) or set(ids) != expected_ku:
        raise ValueError("knowledge-update ledger IDs differ from stage-A effective IDs")
    current = sum(bool(r["current_answer"] and r["current_answer"].casefold() in r["ledger"].casefold())
                  for r in ledgers)
    old_absent = sum(bool(r["stale_answer"] and r["stale_answer"].casefold() not in r["ledger"].casefold())
                     for r in ledgers)
    return {
        "rules_recursive_summary_last8": rates(rules, "full", by_arrangement=True),
        "oracle": {"ledger_full": rates(full, "full", by_arrangement=False),
                   "ledger_last8": rates(last8, "full", by_arrangement=False),
                   "ledger_full_plus_fallback_amp_det_1": rates(full, "amp|det|1.0", by_arrangement=False),
                   "recursive_summary_last8": rates(summary, "full", by_arrangement=False),
                   "ledger_copy": {"n": len(ledgers), "current_phrase_present": current,
                                   "stale_phrase_absent": old_absent}},
        "notes": ["Current/stale phrase checks are literal substring checks, not semantic verification.",
                  "Intervals bootstrap base questions 1000 times, seed 20261122.",
                  "No ledger or conversation text is included."],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for option in ("rules-summary", "rules-natural", "oracle-full", "oracle-last8", "oracle-summary",
                   "oracle-ledgers", "stage-a-summary", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    result = analyze(load(args.rules_summary), load(args.oracle_full), load(args.oracle_last8),
                     load(args.oracle_summary), load(args.oracle_ledgers), result_ids(load(args.rules_natural)),
                     set(meta["sources"]["knowledge_update_oracle"]["effective_ids"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
