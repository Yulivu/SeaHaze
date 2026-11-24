#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from seahaze.constants import SEED, SOURCE_RULES
from seahaze.inputs import build_state_messages
from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.persistence import read_questions
from seahaze.provenance import run_metadata
from seahaze.rules import rule_trigger_variants
from seahaze.scoring import score_preference
from seahaze.text import write_json


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--stage-c-status", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    stage_a = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    effective = set(stage_a["sources"][SOURCE_RULES]["effective_ids"])
    questions = {
        question.question_id: question
        for question in read_questions(args.prepared)
        if question.source == SOURCE_RULES and question.question_id in effective
    }
    c_scores = {row["question_id"]: float(row["a_margin"]) for row in _read_csv(args.stage_c_status)}
    variants = {
        variant.question_id: variant
        for question in questions.values()
        for variant in rule_trigger_variants(question, include_original=False)
    }
    model, tokenizer = load_model_and_tokenizer(args.model)
    seed_everything(SEED)
    evaluations: dict[str, list[dict[str, float | str]]] = defaultdict(list)
    for question_id, expected in c_scores.items():
        variant = variants.get(question_id)
        if variant is None:
            continue
        messages = build_state_messages(variant, "full", tokenizer)[0]
        score = score_preference(
            model,
            tokenizer,
            messages,
            variant.current_answer,
            variant.stale_answer or "",
            variant.candidate_frame,
        )
        evaluations[str(variant.notes["arrangement"])].append(
            {
                "question_id": question_id,
                "a_margin": expected,
                "stage_a_like_margin": score.margin,
                "absolute_difference": abs(score.margin - expected),
            }
        )
    all_rows = [row for rows in evaluations.values() for row in rows]
    result = {
        "metadata": run_metadata(model, tokenizer),
        "rows": len(all_rows),
        "max_absolute_difference": max(
            (float(row["absolute_difference"]) for row in all_rows),
            default=float("nan"),
        ),
        "all_within_1e_6": all(float(row["absolute_difference"]) < 1e-6 for row in all_rows),
        "by_arrangement": dict(evaluations),
    }
    write_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "by_arrangement"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
