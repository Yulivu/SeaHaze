#!/usr/bin/env python3
"""Section 2.4 combined-logit generation; never write generated conversation text."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from seahaze.constants import SOURCE_RULES
from seahaze.contrast import (
    CtxSpec,
    config_needs,
    generate_combined,
    render_messages,
    render_prompt,
    repeated_trigram_share,
)
from seahaze.locate import ideal_location
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import read_questions
from seahaze.s10 import build_specs, point_variants, write_jsonl_line
from seahaze.text import normalize_answer

SEED = 20261122
ARMS = ("amp|det", "sub|det", "both|det", "ada|det")


def assignment(analysis: dict, question_ids: list[str]) -> tuple[dict[str, str], set[str]]:
    grouped = analysis["full"]["groups"]
    ids = sorted({key for group in grouped.values() for key in group})
    np.random.default_rng(SEED).shuffle(ids)
    folds = {key: "a" if i % 2 == 0 else "b" for i, key in enumerate(ids)}
    excluded = set(question_ids) - set(folds)
    # Excluded bases were never used for selection and have no original OOF fold.
    for i, key in enumerate(sorted(excluded)):
        folds[key] = "a" if i % 2 == 0 else "b"
    return folds, excluded


def selected_config(analysis: dict, arm: str, fold: str) -> str:
    param = analysis["methods"][arm]["folds"][fold]["selected"]["param"]
    values = param if isinstance(param, list) else [param]
    return "|".join([arm, *(str(float(value)) for value in values)])


def classify(text: str, current: str, stale: str) -> str:
    normalized = normalize_answer(text)
    correct, wrong = normalize_answer(current), normalize_answer(stale)
    if correct and normalized.startswith(correct):
        return "correct"
    if wrong and normalized.startswith(wrong):
        return "wrong"
    return "neither"


def detector(path: Path) -> dict:
    out = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["base_id"] in out:
                raise ValueError(f"duplicate detector ID: {row['base_id']}")
            out[row["base_id"]] = {k: [tuple(ref) for ref in row[k]] for k in ("upd", "old")}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--u-analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="smoke test only")
    args = parser.parse_args()
    analysis = json.loads(args.u_analysis.read_text(encoding="utf-8"))
    questions = [q for q in read_questions(args.questions) if q.source == SOURCE_RULES]
    if len(questions) != 60:
        raise ValueError(f"expected 60 rule bases, found {len(questions)}")
    folds, excluded = assignment(analysis, [q.question_id for q in questions])
    det = detector(args.detector)
    if set(q.question_id for q in questions) - set(det):
        raise ValueError("detector does not cover all rule bases")
    if args.limit is not None:
        questions = questions[:args.limit]
    done = {}
    if args.out.exists():
        with args.out.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    key = (row["base_id"], row["arm"])
                    if key in done:
                        raise ValueError(f"duplicate output ID: {key}")
                    done[key] = row["config"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(args.model, local_files_only=True, device_map={"": 0})
    for question in questions:
        question = replace(question, notes={**question.notes, "trigger_set": ["paraphrase-1"]})
        variant = point_variants(question)[0]
        specs = build_specs(question, ideal_location(question), det[question.question_id], controls=False,
                            recall_reply=None)
        for arm in ("full", *ARMS):
            config = "full" if arm == "full" else selected_config(analysis, arm, folds[question.question_id])
            key = (question.question_id, arm)
            if key in done:
                if done[key] != config:
                    raise ValueError(f"output config changed: {key}")
                continue
            prompts = {}
            for name in config_needs(config):
                spec = specs[name] or CtxSpec()
                messages, _ = render_messages(variant, spec, tokenizer)
                prompts[name] = render_prompt(tokenizer, messages)
            generated = generate_combined(model, tokenizer, prompts, config, max_new_tokens=48)
            lp = generated["full_lp"]
            if not lp or not all(math.isfinite(value) for value in lp):
                raise ValueError(f"non-finite or empty generated log probabilities: {key}")
            row = {"base_id": question.question_id, "arrangement": question.notes["arrangement"],
                   "variant": "paraphrase-1", "arm": arm, "config": config,
                   "fold": folds[question.question_id], "excluded_from_u_selection": question.question_id in excluded,
                   "classification": classify(generated["text"], question.current_answer, question.stale_answer or ""),
                   "generated_tokens": len(generated["ids"]), "scored_tokens_including_eos": len(lp),
                   "full_mean_log_likelihood": sum(lp) / len(lp),
                   "repeated_trigram_share": repeated_trigram_share(generated["ids"])}
            write_jsonl_line(args.out, row)
            print(f"[u-generate] base={question.question_id} arm={arm}", flush=True)


if __name__ == "__main__":
    main()
