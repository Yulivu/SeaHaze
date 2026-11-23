#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from seahaze.constants import PATCHKV_LAMBDA0, SOURCE_RULES
from seahaze.fast_patching import fit_references_fast
from seahaze.inputs import build_state_messages
from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.patch_references import (
    load_references,
    references_for_sessions,
    save_references,
)
from seahaze.patching import Patcher, fit_reference_patch
from seahaze.persistence import read_questions
from seahaze.scoring import score_preference
from seahaze.text import write_json


def _shortest(questions, source: str, tokenizer):
    def length(question):
        return sum(
            len(tokenizer(message.content, add_special_tokens=False).input_ids)
            for session in question.old_sessions
            for message in session.messages
        )

    return min((question for question in questions if question.source == source), key=length)


def _score(model, tokenizer, question):
    messages = build_state_messages(question, "none", tokenizer)[0]
    return score_preference(
        model,
        tokenizer,
        messages,
        question.current_answer,
        question.stale_answer or "",
        question.candidate_frame,
    )


def _old_phase(model, tokenizer, questions, refs_dir: Path, output_dir: Path):
    for question in questions:
        references, _ = references_for_sessions(
            model,
            tokenizer,
            question.old_sessions,
            system_prompt=question.system_prompt,
            eval_question=question.question,
            include_self_study=False,
            rule_question=question if question.source == SOURCE_RULES else None,
            include_rule_demo=False,
        )
        ref_path = refs_dir / f"{question.question_id}.jsonl"
        save_references(ref_path, references)
        with Patcher(model) as patcher:
            result = fit_reference_patch(
                model,
                tokenizer,
                patcher,
                references,
                method="patchkv",
            )
            score = _score(model, tokenizer, question)
            torch.save(
                {layer: tensor.detach().cpu() for layer, tensor in patcher.patches.items()},
                output_dir / f"{question.question_id}-old.pt",
            )
        write_json(
            output_dir / f"{question.question_id}-old.json",
            {
                "question_id": question.question_id,
                "old_seconds": result.elapsed_seconds,
                "margin": score.margin,
            },
        )


def _fast_phase(model, tokenizer, questions, refs_dir: Path, output_dir: Path):
    results = []
    for question in questions:
        references = load_references(refs_dir / f"{question.question_id}.jsonl")
        with Patcher(model) as patcher:
            result = fit_references_fast(
                model,
                tokenizer,
                patcher,
                references,
                method="patchkv",
                lambda0=PATCHKV_LAMBDA0,
            )
            score = _score(model, tokenizer, question)
            old = torch.load(
                output_dir / f"{question.question_id}-old.pt",
                map_location="cpu",
            )
            layer_errors = [
                {
                    "layer": layer,
                    "relative_error": float(
                        torch.linalg.vector_norm(patcher.patches[layer].float().cpu() - old[layer].float())
                        / torch.linalg.vector_norm(old[layer].float()).clamp_min(1e-12)
                    ),
                }
                for layer in sorted(old)
            ]
        old_meta = json.loads((output_dir / f"{question.question_id}-old.json").read_text())
        results.append(
            {
                "question_id": question.question_id,
                "old_seconds": old_meta["old_seconds"],
                "fast_seconds": result.elapsed_seconds,
                "max_patch_relative_error": max(row["relative_error"] for row in layer_errors),
                "m_difference": score.margin - old_meta["margin"],
                "layer_errors": layer_errors,
            }
        )
    passed = all(row["max_patch_relative_error"] < 1e-3 and abs(row["m_difference"]) < 0.02 for row in results)
    write_json(output_dir / "fast_equivalence.json", {"passed": passed, "results": results})
    print(json.dumps({"passed": passed, "results": results}, indent=2))
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--phase", choices=["old", "fast"], required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    seed_everything(20261122)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = args.work_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(args.model)
    questions = read_questions(args.prepared)
    selected = [
        _shortest(questions, "knowledge_update_distractor", tokenizer),
        _shortest(questions, SOURCE_RULES, tokenizer),
    ]
    if args.phase == "old":
        _old_phase(model, tokenizer, selected, refs_dir, args.work_dir)
        print("old phase complete")
        return 0
    return _fast_phase(model, tokenizer, selected, refs_dir, args.work_dir)


if __name__ == "__main__":
    raise SystemExit(main())
