#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from seahaze.constants import PATCHKV_LAMBDA0, SEED
from seahaze.modeling import load_model_and_tokenizer, model_device
from seahaze.patching import (
    Patcher,
    capture_student_layer,
    capture_teacher,
    transformer_layers,
)
from seahaze.schema import Message, PatchReference
from seahaze.text import write_json


def squad_references(
    limit: int,
    tokenizer,
    *,
    squad_path: Path | None = None,
) -> list[PatchReference]:
    if squad_path is None:
        raise ValueError("--squad-path is required for the offline Batch-1 B2 check")
    import pandas as pd

    dataset = pd.read_parquet(squad_path).to_dict(orient="records")
    references = []
    seen: set[str] = set()
    for row in dataset:
        context = str(row["context"])
        if context in seen:
            continue
        seen.add(context)
        answers = row["answers"]
        answer = str(answers["text"][0] if isinstance(answers, dict) else answers[0])
        question = str(row["question"])
        request = Message("user", question)
        teacher = [Message("system", "You are a helpful assistant."), Message("user", context), request]
        student = [Message("system", "You are a helpful assistant."), request]
        if len(tokenizer(answer, add_special_tokens=False).input_ids) == 0:
            continue
        references.append(PatchReference(teacher, student, answer, "squad"))
        if len(references) == limit:
            break
    return references


def relative_error(left: torch.Tensor, right: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(right).clamp_min(1e-12)
    return float(torch.linalg.vector_norm(left - right) / denominator)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--patchkv-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", type=int, default=3)
    parser.add_argument("--squad-path", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.patchkv_root.resolve()))
    from patching.patch import RidgeAccumulator

    torch.manual_seed(SEED)
    model, tokenizer = load_model_and_tokenizer(args.model, attention="sdpa")
    references = squad_references(
        args.contexts,
        tokenizer,
        squad_path=args.squad_path,
    )
    if len(references) != args.contexts:
        raise RuntimeError(f"Expected {args.contexts} contexts, found {len(references)}")
    rows = []
    with Patcher(model) as patcher:
        teacher_outputs = [capture_teacher(model, tokenizer, reference) for reference in references]
        for layer_index, layer in enumerate(transformer_layers(model)):
            width, hidden_width = layer.mlp.down_proj.weight.shape
            official = RidgeAccumulator(width, hidden_width, model_device(model))
            key_parts = []
            target_parts = []
            for ref_index, reference in enumerate(references):
                keys, student_output = capture_student_layer(
                    model,
                    tokenizer,
                    reference,
                    layer_index,
                )
                teacher = teacher_outputs[ref_index][layer_index].to(model_device(model))
                student_rows = keys.reshape(-1, keys.shape[-1]).float()
                target_rows = (teacher - student_output.float()).reshape(-1, student_output.shape[-1])
                official.add_rows(target_rows, student_rows)
                key_parts.append(student_rows)
                target_parts.append(target_rows)
            keys_all = torch.cat(key_parts)
            targets_all = torch.cat(target_parts)
            official_patch, official_alpha = official.solve(PATCHKV_LAMBDA0)
            from seahaze.estimator import solve_layer

            ours = solve_layer(
                keys_all,
                targets_all,
                torch.zeros(
                    hidden_width,
                    hidden_width,
                    device=model_device(model),
                    dtype=torch.float32,
                ),
                lambda0=PATCHKV_LAMBDA0,
            )
            error = relative_error(ours.delta, official_patch)
            rows.append(
                {
                    "layer": layer_index,
                    "relative_error": error,
                    "official_lambda": official_alpha,
                    "sea_lambda": ours.lambda_value,
                    "rows": int(keys_all.shape[0]),
                }
            )
            if error >= 1e-3:
                write_json(
                    args.output,
                    {"passed": False, "contexts": len(references), "layers": rows},
                )
                raise SystemExit(f"Layer {layer_index} relative error {error} >= 1e-3")
            patcher.add_patch(layer_index, official_patch.float())
    write_json(
        args.output,
        {
            "passed": True,
            "contexts": len(references),
            "max_relative_error": max(row["relative_error"] for row in rows),
            "layers": rows,
        },
    )
    print(json.dumps({"passed": True, "layers": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
