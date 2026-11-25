#!/usr/bin/env python3
"""Aggregate completed generation and thinking runs without reproducing generated text."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize(generation: list[dict], thinking: list[dict], expected_ku: int) -> dict:
    keys = {(r["base_id"], r["arm"]) for r in generation}
    if len(generation) != 300 or len(keys) != 300:
        raise ValueError("generation is incomplete or contains duplicate base/arm records")
    if set(r["arm"] for r in generation) != {"full", "amp|det", "sub|det", "both|det", "ada|det"}:
        raise ValueError("generation arm set does not match scope")
    for arm in {r["arm"] for r in generation}:
        if sum(r["arm"] == arm for r in generation) != 60:
            raise ValueError(f"incomplete generation arm {arm}")
    tkeys = {(r["source"], r["base_id"]) for r in thinking}
    if len(tkeys) != len(thinking) or len(thinking) != 60 + expected_ku:
        raise ValueError("thinking run incomplete or duplicate")
    if sum(r["source"] == "ritual_rules" for r in thinking) != 60:
        raise ValueError("thinking rule count mismatch")
    if sum(r["source"] == "knowledge_update_oracle" for r in thinking) != expected_ku:
        raise ValueError("thinking oracle count mismatch")
    grouped = defaultdict(list)
    for row in generation:
        if not math.isfinite(row["full_mean_log_likelihood"]) or not math.isfinite(row["repeated_trigram_share"]):
            raise ValueError("non-finite generation statistic")
        grouped[(row["arm"], row["arrangement"])].append(row)
        grouped[(row["arm"], "all")].append(row)
    generation_summary = {}
    for (arm, arrangement), values in grouped.items():
        generation_summary[f"{arm}|{arrangement}"] = {
            "n": len(values), "classification": dict(Counter(r["classification"] for r in values)),
            "mean_full_log_likelihood_per_token_including_eos": float(np.mean(
                [r["full_mean_log_likelihood"] for r in values])),
            "mean_repeated_trigram_share": float(np.mean([r["repeated_trigram_share"] for r in values])),
        }
    groups = defaultdict(list)
    for row in thinking:
        if not math.isfinite(row["margin"]):
            raise ValueError("non-finite thinking margin")
        groups[(row["source"], row.get("arrangement") or "all")].append(row)
        if row["source"] == "ritual_rules" and row.get("arrangement") in ("modify", "withdraw"):
            groups[(row["source"], "modify+withdraw")].append(row)
    thinking_summary = {}
    for (source, arrangement), values in groups.items():
        errors = np.asarray([int(r["error"]) for r in values])
        rng = np.random.default_rng(20261122)
        samples = rng.integers(0, len(errors), (1000, len(errors)))
        rates = errors[samples].mean(axis=1)
        mentioned = [r["update_mentioned"] for r in values if r["update_mentioned"] is not None]
        thinking_summary[f"{source}|{arrangement}"] = {
            "n": len(values), "errors": int(errors.sum()), "error_rate": float(errors.mean()),
            "interval": [float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975))],
            "update_mentioned": sum(mentioned), "mention_applicable": len(mentioned),
            "forced_think_close": sum(r["forced_think_close"] for r in values),
        }
    return {"generation": generation_summary, "thinking": thinking_summary,
            "notes": ["No generated text or thought traces are included.",
                      "Thinking intervals resample base questions 1000 times, seed 20261122.",
                      "Update mention is a heuristic string match, not semantic verification."]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--thinking", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    expected_ku = min(60, len(summary["sources"]["knowledge_update_oracle"]["effective_ids"]))
    result = summarize(read_rows(args.generation), read_rows(args.thinking), expected_ku)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
