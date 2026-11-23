#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from seahaze.constants import PATCHKV_LAMBDA0, SOURCE_RULES
from seahaze.fast_patching import fit_references_fast
from seahaze.inputs import build_state_messages
from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.patch_references import references_for_sessions
from seahaze.patching import Patcher, fit_reference_patch
from seahaze.persistence import read_questions
from seahaze.scoring import score_preference
from seahaze.text import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed_everything(20261122)
    model, tokenizer = load_model_and_tokenizer(args.model)
    questions = read_questions(args.prepared)

    def session_tokens(question):
        return sum(
            len(tokenizer(message.content, add_special_tokens=False).input_ids)
            for session in question.old_sessions
            for message in session.messages
        )

    selected = [
        min(
            (question for question in questions if question.source == "knowledge_update_distractor"),
            key=session_tokens,
        ),
        min(
            (question for question in questions if question.source == SOURCE_RULES),
            key=session_tokens,
        ),
    ]
    results = []
    for question in selected:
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
        with Patcher(model) as old_patcher:
            old_result = fit_reference_patch(
                model,
                tokenizer,
                old_patcher,
                references,
                method="patchkv",
            )
            messages = build_state_messages(question, "none", tokenizer)[0]
            old_score = score_preference(
                model,
                tokenizer,
                messages,
                question.current_answer,
                question.stale_answer or "",
                question.candidate_frame,
            )
            old_patches = {layer: tensor.detach().cpu().clone() for layer, tensor in old_patcher.patches.items()}
            old_seconds = old_result.elapsed_seconds
        del old_result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        with Patcher(model) as fast_patcher:
            fast_result = fit_references_fast(
                model,
                tokenizer,
                fast_patcher,
                references,
                method="patchkv",
                lambda0=PATCHKV_LAMBDA0,
            )
            fast_score = score_preference(
                model,
                tokenizer,
                messages,
                question.current_answer,
                question.stale_answer or "",
                question.candidate_frame,
            )
        layer_errors = []
        for layer in sorted(old_patches):
            old = old_patches[layer].float()
            new = fast_patcher.patches[layer].float()
            layer_errors.append(
                {
                    "layer": layer,
                    "relative_error": float(
                        torch.linalg.vector_norm(new - old) / torch.linalg.vector_norm(old).clamp_min(1e-12)
                    ),
                }
            )
        results.append(
            {
                "question_id": question.question_id,
                "source": question.source,
                "old_seconds": old_seconds,
                "fast_seconds": fast_result.elapsed_seconds,
                "max_patch_relative_error": max(row["relative_error"] for row in layer_errors),
                "m_difference": fast_score.margin - old_score.margin,
                "layers": layer_errors,
            }
        )
    passed = all(row["max_patch_relative_error"] < 1e-3 and abs(row["m_difference"]) < 0.02 for row in results)
    write_json(args.output, {"passed": passed, "results": results})
    print(json.dumps({"passed": passed, "results": results}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
