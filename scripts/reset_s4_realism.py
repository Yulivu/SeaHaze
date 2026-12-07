#!/usr/bin/env python3
"""Compare generated and real change messages with sentence embeddings."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from seahaze.reset.checks import words
from seahaze.reset.realism import embedding_authenticity_auc


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean_pool(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1)


def _embed(texts: list[str], model, tokenizer, *, batch_size: int) -> np.ndarray:
    output = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            output.append(_mean_pool(hidden, encoded["attention_mask"]).float().cpu().numpy())
    return np.vstack(output)


def _length_summary(texts: list[str]) -> dict:
    lengths = [len(words(text)) for text in texts]
    return {
        "n": len(lengths),
        "mean_words": statistics.fmean(lengths),
        "median_words": statistics.median(lengths),
        "min_words": min(lengths),
        "max_words": max(lengths),
    }


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    generated = []
    generated_ambiguity = []
    for item in items:
        if item.get("operation") not in {"revoke", "revise"} or item.get("ambiguity") == "L0":
            continue
        index = item.get("positions", {}).get("update_message_index")
        if index is None:
            continue
        generated.append(str(item["messages"][int(index)]["content"]))
        generated_ambiguity.append(str(item["ambiguity"]))
    classifications = {
        str(row["item_id"]): row
        for row in _read_jsonl(args.classified)
        if str(row.get("category")) == "C" and str(row.get("change_kind")) in {"revoke", "revise"}
    }
    real = []
    real_ambiguity = []
    for row in _read_jsonl(args.candidates):
        classification = classifications.get(str(row["item_id"]))
        if classification is None:
            continue
        real.append(str(row["text_private"]))
        real_ambiguity.append(str(classification.get("ambiguity") or "unknown"))
    rng = random.Random(args.seed)
    count = min(args.max_per_class, len(real), len(generated))
    if count < 2:
        raise ValueError("at least two real and two generated change messages are required")
    real_indices = sorted(rng.sample(range(len(real)), count))
    generated_indices = sorted(rng.sample(range(len(generated)), count))
    real = [real[index] for index in real_indices]
    real_ambiguity = [real_ambiguity[index] for index in real_indices]
    generated = [generated[index] for index in generated_indices]
    generated_ambiguity = [generated_ambiguity[index] for index in generated_indices]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    encoder = model.model
    real_embeddings = _embed(real, encoder, tokenizer, batch_size=args.batch_size)
    generated_embeddings = _embed(generated, encoder, tokenizer, batch_size=args.batch_size)
    report = {
        "model": args.model_label,
        "sampling": "equal class sizes, deterministic without replacement",
        "auc": embedding_authenticity_auc(
            real_embeddings,
            generated_embeddings,
            test_fraction=args.test_fraction,
            seed=args.seed,
        ),
        "real": {
            "length": _length_summary(real),
            "ambiguity": {
                value: real_ambiguity.count(value) / len(real_ambiguity)
                for value in sorted(set(real_ambiguity))
            },
        },
        "generated": {
            "length": _length_summary(generated),
            "ambiguity": {
                value: generated_ambiguity.count(value) / len(generated_ambiguity)
                for value in sorted(set(generated_ambiguity))
            },
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "s4_realism_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--classified", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-label", default="Qwen3.8-27B mean-pooled hidden state")
    parser.add_argument("--max-per-class", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
