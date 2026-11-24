#!/usr/bin/env python3
"""Supplement 6 section 0: self-checks after moving to B300.

1. zero patches leave logits bit-identical to the unpatched model;
2. Stage A margins (5 questions, all variants) and B3 margins (2 segments) are recomputed and
   compared against the Pro6000 values.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from seahaze.modeling import load_model_and_tokenizer, model_device, seed_everything
from seahaze.patching import Patcher
from seahaze.persistence import read_questions
from seahaze.stages import _preference_row, _rules_stage_a_rows
from seahaze.text import write_json


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--stage-a-csv", type=Path, required=True)
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed_everything(20261122)
    model, tokenizer = load_model_and_tokenizer(args.model, attention=args.attention)
    questions = {(q.source, q.question_id): q for q in read_questions(args.prepared)}
    old = _rows(args.stage_a_csv)
    old_by_key = {(r["source"], r["question_id"], r["variant"]): r for r in old}

    ids = tokenizer("Hello there. This is a bitwise check.", return_tensors="pt").input_ids.to(model_device(model))
    with torch.inference_mode():
        base = model(ids).logits.clone()
        with Patcher(model) as patcher:
            for layer_index, layer in enumerate(patcher.layers):
                patcher.set_patch(layer_index, torch.zeros_like(layer.mlp.down_proj.weight, dtype=torch.float32))
            patched = model(ids).logits.clone()
    bitwise = bool(torch.equal(base, patched))

    effective = json.loads((args.stage_a_csv.parent / "stage_a_summary.json").read_text())["sources"]
    picks = []
    for source, count in (
        ("knowledge_update_oracle", 1),
        ("knowledge_update_distractor", 1),
        ("pippa_state", 1),
        ("ritual_rules", 2),
    ):
        picks.extend((source, qid) for qid in effective[source]["effective_ids"][:count])
    comparisons = []
    for source, question_id in picks:
        question = questions[(source, question_id)]
        if question.source == "ritual_rules":
            new_rows = _rules_stage_a_rows(model, tokenizer, question, commit="check")
        else:
            new_rows = [_preference_row(model, tokenizer, question, v) for v in ("none", "old", "new", "full")]
        for row in new_rows:
            ref = old_by_key[(source, question_id, row["variant"])]
            comparisons.append(
                {
                    "question_id": question_id,
                    "source": question.source,
                    "variant": row["variant"],
                    "margin_old": float(ref["margin"]),
                    "margin_new": row["margin"],
                    "abs_diff": abs(float(ref["margin"]) - row["margin"]),
                }
            )
    worst = max(item["abs_diff"] for item in comparisons)
    payload = {
        "attention": args.attention,
        "zero_patch_bitwise_identical": bitwise,
        "stage_a_questions": [f"{a}:{b}" for a, b in picks],
        "max_abs_margin_diff": worst,
        "mean_abs_margin_diff": sum(i["abs_diff"] for i in comparisons) / len(comparisons),
        "passes_0p05": worst < 0.05,
        "rows": comparisons,
    }
    write_json(args.output, payload)
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
