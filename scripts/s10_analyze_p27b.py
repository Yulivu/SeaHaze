#!/usr/bin/env python3
"""Analyze completed 27B results using the 27B model's own effective-question filter."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    ids = [row["info"]["base_id"] for row in rows]
    if len(ids) != len(set(ids)) or any(len(row["points"]) != 1 for row in rows):
        raise ValueError(f"duplicate IDs or unexpected point count: {path}")
    return rows


def margin(point: dict, config: str) -> float:
    pair = point["scores"][config]
    value = float(pair[0]) - float(pair[1])
    if not math.isfinite(value):
        raise ValueError(f"non-finite margin for {config}")
    return value


def effective_rules(rows: list[dict]) -> list[dict]:
    for row in rows:
        if not math.isfinite(float(row["info"]["rule_visible_margin"])):
            raise ValueError("non-finite rule-visible margin")
    return [row for row in rows if float(row["info"]["rule_visible_margin"]) > 0]


def effective_ku(rows: list[dict]) -> list[dict]:
    return [row for row in rows if margin(row["points"][0], "ctx|old") < 0
            and margin(row["points"][0], "ctx|new") > 0]


def interval(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "low": None, "high": None}
    numbers = np.asarray(values, dtype=float)
    samples = np.random.default_rng(20261122).integers(0, len(numbers), (1000, len(numbers)))
    draws = numbers[samples].mean(axis=1)
    return {"n": len(numbers), "sum": float(numbers.sum()), "mean": float(numbers.mean()),
            "low": float(np.quantile(draws, 0.025)), "high": float(np.quantile(draws, 0.975))}


def metrics(rows: list[dict], config: str, *, rules: bool) -> dict:
    grouped = defaultdict(list)
    paired = defaultdict(list)
    for row in rows:
        point = row["points"][0]
        group = point["arrangement"] if rules else "stale"
        error = int(margin(point, config) <= 0)
        base_error = int(margin(point, "full") <= 0)
        grouped[group].append(error)
        paired[group].append(error - base_error)
        if rules and group in ("modify", "withdraw"):
            grouped["modify+withdraw"].append(error)
            paired["modify+withdraw"].append(error - base_error)
    return {group: {"error": interval(values), "paired_minus_full": interval(paired[group])}
            for group, values in grouped.items()}


def analyze(rows: list[dict], *, rules: bool) -> dict:
    effective = effective_rules(rows) if rules else effective_ku(rows)
    if not effective:
        return {"prepared_n": len(rows), "effective_n": 0, "effective_ids": [],
                "status": "NO_EFFECTIVE_QUESTIONS", "configs": {}, "best_test_set_selected": {}}
    common = set(effective[0]["points"][0]["scores"])
    for row in effective[1:]:
        common.intersection_update(row["points"][0]["scores"])
    families = ("amp", "sub", "both", "ada")
    configs = sorted(name for name in common
                     if name == "full" or name in ("ctx|fixed_ideal", "ctx|fixed_append")
                     or (name.split("|")[0] in families and name.split("|")[1] in ("ideal", "det")))
    results = {name: metrics(effective, name, rules=rules) for name in configs}
    group = "modify+withdraw" if rules else "stale"
    best = {}
    for family in families:
        for loc in ("ideal", "det"):
            names = [name for name in configs if name.startswith(f"{family}|{loc}|") and group in results[name]]
            if names:
                chosen = min(names, key=lambda name: (results[name][group]["error"]["mean"], name))
                best[f"{family}|{loc}"] = {"config": chosen, **results[chosen][group]}
    full = results["full"]
    weakness = {key: value["error"]["mean"] < 0.2 for key, value in full.items()
                if rules and key in ("modify", "withdraw", "modify+withdraw")}
    return {"prepared_n": len(rows), "effective_n": len(effective),
            "effective_ids": [row["info"]["base_id"] for row in effective],
            "full_problem_weak_below_0.20": weakness, "configs": results,
            "best_test_set_selected": best}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--distractor", type=Path, required=True)
    parser.add_argument("--expected-questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Expected questions use a different JSONL schema than per-base result rows.
    with args.expected_questions.open(encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle if line.strip()]
    rules, oracle, distractor = (read_rows(path) for path in (args.rules, args.oracle, args.distractor))
    for source, rows in (("ritual_rules", rules), ("knowledge_update_oracle", oracle),
                         ("knowledge_update_distractor", distractor)):
        if source == "ritual_rules":
            if len(rows) != 60:
                raise ValueError("27B rules incomplete")
            continue
        expected = {q["question_id"] for q in questions if q["source"] == source}
        actual = {r["info"]["base_id"] for r in rows}
        if actual != expected:
            raise ValueError(f"27B {source} incomplete: {len(actual)}/{len(expected)}")
    result = {"model": "Qwen3.8-27B", "thinking": "disabled", "rules": analyze(rules, rules=True),
              "lme_oracle": analyze(oracle, rules=False), "lme_distractor": analyze(distractor, rules=False),
              "notes": ["Effective questions selected from 27B's own first/old/new scoring.",
                        "One paraphrase per rule base; bootstrap 1000 base draws, seed 20261122.",
                        "Best method parameters are selected on the test set; paired intervals ignore selection."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
