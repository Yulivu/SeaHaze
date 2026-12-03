#!/usr/bin/env python3
"""Supplement 32 Section 1: D-4 detection (best update per target) on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import s20_lookback_run as old
from scripts import s31_cpu
from scripts.s22_chain_filter import chain_filter


def _d4(candidates, threshold):
    output = {}
    for item_id, rows in candidates.items():
        best = {}
        for row in rows:
            if row["s"] is None:
                continue
            current = best.get(row["target"])
            if current is None or row["s"] > current["s"]:
                best[row["target"]] = row
        values = {
            (target, row["update"])
            for target, row in best.items()
            if row["s"] > threshold
        }
        output[item_id] = set(chain_filter(values))
    return output


def _row(dev1, dev2, c1, c2, threshold, d1_dev2):
    d1 = _d4(c1, threshold)
    d2 = _d4(c2, threshold)
    m1 = s31_cpu._method_metrics(dev1, d1)
    m2 = s31_cpu._method_metrics(dev2, d2)
    recovered = 0
    still = 0
    for item in dev2:
        if item["group"] not in {"revoke", "revise"}:
            continue
        pair = (
            int(item["rule_index"]),
            int(item["annotated_update_index"]),
        )
        if pair in d1_dev2[item["item_id"]]:
            continue
        if pair in d2[item["item_id"]]:
            recovered += 1
        else:
            still += 1
    eligible = all(
        m[group]["rule_detected"]
        <= (0.05 if group == "keep" else 0.10) * m[group]["n"]
        for m in (m1, m2)
        for group in ("keep", "hardneg")
    )
    return {
        "threshold": threshold,
        "eligible": eligible,
        "recall_total": m1["recall"]["k"] + m2["recall"]["k"],
        "dev1": m1,
        "dev2": m2,
        "dev2_misses_recovered": recovered,
        "dev2_misses_remaining": still,
    }


def run(args) -> int:
    dev1, _heads = old._load_items(args)
    dev2 = s31_cpu._load_items(args.dev2_items)
    profiles1 = s31_cpu._profiles(dev1, args.dev1_profiles)
    profiles2 = s31_cpu._profiles(dev2, args.dev2_profiles)
    scores1 = s31_cpu._scores(args.dev1_scores)
    scores2 = s31_cpu._scores(args.dev2_scores)
    candidates1 = s31_cpu._candidates(dev1, profiles1, scores1, 2)
    candidates2 = s31_cpu._candidates(dev2, profiles2, scores2, 2)
    d1m1 = s31_cpu._method_metrics(dev1, s31_cpu._filtered(candidates1, -2.0))
    d1d2 = s31_cpu._filtered(candidates2, -2.0)
    d1m2 = s31_cpu._method_metrics(dev2, d1d2)
    baseline = {
        "threshold": -2.0,
        "recall_total": d1m1["recall"]["k"] + d1m2["recall"]["k"],
        "dev1": d1m1,
        "dev2": d1m2,
    }
    grid = [
        _row(dev1, dev2, candidates1, candidates2, -4 + 0.25 * step, d1d2)
        for step in range(17)
    ]
    eligible = [row for row in grid if row["eligible"]]
    best = None
    if eligible:
        best = max(
            eligible,
            key=lambda r: (r["recall_total"], -r["threshold"]),
        )
    selected = "D-1"
    if best is not None and best["recall_total"] > baseline["recall_total"]:
        selected = "D-4"
    report = {
        "phase": "S32_D4_detection",
        "D1_baseline": baseline,
        "D4_grid": grid,
        "D4_best_eligible": best,
        "selected": selected,
        "selected_threshold": best["threshold"] if selected == "D-4" else -2.0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--dev1-profiles", type=Path, required=True)
    parser.add_argument("--dev1-scores", type=Path, required=True)
    parser.add_argument("--dev2-items", type=Path, required=True)
    parser.add_argument("--dev2-profiles", type=Path, required=True)
    parser.add_argument("--dev2-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
