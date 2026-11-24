#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from seahaze.constants import BOOTSTRAP_SAMPLES, SEED, SOURCE_RULES
from seahaze.metrics import bootstrap_proportion
from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.persistence import read_questions
from seahaze.provenance import run_metadata
from seahaze.stages import _preference_row, _temporary_question
from seahaze.text import write_json


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _effective_ids(path: Path) -> set[str]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    return set(summary["sources"][SOURCE_RULES]["effective_ids"])


def _interval(values: list[float]) -> dict[str, float | int]:
    return bootstrap_proportion(
        [value <= 0 for value in values],
        samples=BOOTSTRAP_SAMPLES,
        seed=SEED,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--stage-a-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    effective = _effective_ids(args.stage_a_summary)
    questions = [
        question
        for question in read_questions(args.prepared)
        if question.source == SOURCE_RULES and question.question_id in effective
    ]
    existing: dict[tuple[str, str], float] = {}
    for row in _read_csv(args.stage_a_scores):
        if row["source"] == SOURCE_RULES:
            existing[(row["question_id"], row["variant"])] = float(row["margin"])

    model, tokenizer = load_model_and_tokenizer(args.model)
    seed_everything(SEED)
    scores: list[dict[str, object]] = []
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for question in questions:
        arrangement = str(question.notes["arrangement"])
        for variant, sessions in (
            ("last", [question.new_sessions[-1]]),
            ("third", [question.new_sessions[0]]),
        ):
            temporary = _temporary_question(question, sessions)
            row = _preference_row(model, tokenizer, temporary, "full")
            margin = float(row["margin"])
            grouped[arrangement][variant].append(margin)
            scores.append(
                {
                    "question_id": question.question_id,
                    "arrangement": arrangement,
                    "variant": variant,
                    "margin": margin,
                    "stale_biased": int(margin <= 0),
                }
            )
        for variant in ("full", "ideal", "append"):
            margin = existing[(question.question_id, variant)]
            grouped[arrangement][variant].append(margin)

    result = {
        "metadata": run_metadata(model, tokenizer),
        "n_by_arrangement": {
            arrangement: len(values["full"])
            for arrangement, values in grouped.items()
        },
        "error_by_arrangement_and_input": {
            arrangement: {
                variant: _interval(values[variant])
                for variant in ("full", "last", "third", "ideal", "append")
            }
            for arrangement, values in grouped.items()
        },
        "scores": scores,
    }
    write_json(args.output, result)
    print(json.dumps(result["error_by_arrangement_and_input"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
