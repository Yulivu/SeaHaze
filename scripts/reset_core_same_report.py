#!/usr/bin/env python3
"""Rescore saved core responses after matrix and same-value revision filtering."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _metric, _score
from scripts.reset_p11_a_dev import _private_create, validate_items
from seahaze.reset.design import p7_design_valid
from seahaze.reset.evaluation import scored_response
from seahaze.reset.metrics import paired_by_base
from seahaze.reset.revision_values import revision_value_status

CONDITIONS = ("none", "latest")


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def selected_items(items):
    validate_items(items)
    return {str(item["item_id"]): item for item in items if p7_design_valid(item)
            and revision_value_status(item) in {"not_applicable", "different"}}


def recover(selected, responses, saved_scores, clues):
    saved = {}
    for row in saved_scores:
        key = (str(row["item_id"]), row["condition"])
        if key[0] not in selected:
            continue
        if key[1] not in CONDITIONS or key in saved:
            raise ValueError("unexpected or duplicate saved score")
        saved[key] = row
    expected = {(item_id, condition) for item_id in selected for condition in CONDITIONS}
    if set(saved) != expected:
        raise ValueError("incomplete saved score coverage")
    result, seen = [], set()
    for response in responses:
        key = (str(response["item_id"]), response["condition"])
        if key[0] not in selected:
            continue
        if key not in saved or key in seen:
            raise ValueError("unexpected or duplicate saved response")
        seen.add(key)
        item = selected[key[0]]
        scored = _score(item, response, clues)
        official = scored_response(item, response)
        # The historical scorer treats non-ok response statuses as invalid,
        # whereas _score alone scores their text regardless of status.
        for field in ("valid", "raw_correct", "gated_correct"):
            scored[field] = official[field]
        stored = saved[key]
        if any(scored[field] != stored[field] for field in ("valid", "raw_correct", "gated_correct")):
            raise ValueError("recomputed score disagrees with saved score")
        result.append(scored)
    if seen != expected:
        raise ValueError("incomplete saved response coverage")
    return result


def summarize(scored):
    def measures(selected):
        metrics = _metric(selected)
        if metrics:
            metrics["correct"] = sum(row["gated_correct"] for row in selected)
            metrics["invalid"] = sum(not row["valid"] for row in selected)
        return metrics

    all_rows = {condition: [row for row in scored if row["condition"] == condition] for condition in CONDITIONS}
    tables = {"all": {condition: measures(all_rows[condition]) for condition in CONDITIONS}}
    for dimension in ("reset_type", "operation", "ambiguity", "r_count", "history_tokens"):
        tables[dimension] = {}
        for value in sorted({str(row.get(dimension)) for row in scored}):
            tables[dimension][value] = {
                condition: measures([row for row in all_rows[condition] if str(row.get(dimension)) == value])
                for condition in CONDITIONS
            }
    return {"tables": tables, "latest_minus_none": paired_by_base(
        scored, left_condition="latest", right_condition="none", draws=1000,
    )}


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "responses", "scores", "phrase-table", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", choices=("qwen", "gemma", "mistral"), required=True)
    args = parser.parse_args()
    items = list(rows(args.items))
    selected = selected_items(items)
    counts = Counter(revision_value_status(item) for item in items if p7_design_valid(item))
    clues = _clue_phrases(json.loads(args.phrase_table.read_text(encoding="utf-8")))
    scored = recover(selected, rows(args.responses), rows(args.scores), clues)
    result = {"model": args.model, "historical_replies": True, "uniqueness_filter": False,
              "total_items": len(items), "selected_items": len(selected),
              "design_valid_revision_status": dict(sorted(counts.items())), **summarize(scored)}
    _private_create(args.out, result)
    print(json.dumps({"model": args.model, "items": len(selected), "rows": len(scored),
                      "counts": {name: {key: value[key] for key in ("n", "correct", "invalid")}
                                 for name, value in result["tables"]["all"].items()}}), flush=True)


if __name__ == "__main__":
    main()
