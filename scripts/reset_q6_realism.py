#!/usr/bin/env python3
"""Q6 few-shot realism generation and dialogue-grouped authentication."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from seahaze.reset.checks import words
from seahaze.reset.metrics import binary_auc
from seahaze.reset.updates import update_prompt, validate_update


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _split_base_ids(base_ids: set[str], test_fraction: float, seed: int) -> tuple[set[str], set[str]]:
    values = sorted(base_ids)
    if len(values) < 2:
        raise ValueError("at least two base dialogues are required")
    random.Random(seed).shuffle(values)
    test_count = min(len(values) - 1, max(1, round(len(values) * test_fraction)))
    return set(values[test_count:]), set(values[:test_count])


def _real_rows(candidates: list[dict[str, Any]], classified: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = {
        str(row["item_id"]): row
        for row in classified
        if str(row.get("category")) == "C"
        and str(row.get("change_kind")) in {"revoke", "revise"}
    }
    output = []
    seen = set()
    for row in candidates:
        label = labels.get(str(row["item_id"]))
        if label is None:
            continue
        key = (str(row["base_id"]), str(row["text_private"]))
        if key in seen:
            continue
        seen.add(key)
        output.append(
            {
                "base_id": str(row["base_id"]),
                "item_id": str(row["item_id"]),
                "operation": str(label["change_kind"]),
                "ambiguity": str(label.get("ambiguity") or "unknown"),
                "text_private": str(row["text_private"]),
            }
        )
    return output


def _training_examples(real_rows: list[dict[str, Any]], train_ids: set[str], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    output = []
    for operation in ("revoke", "revise"):
        values = [row for row in real_rows if row["base_id"] in train_ids and row["operation"] == operation]
        if not values:
            continue
        output.extend(rng.sample(values, min(2, len(values))))
    if not {row["operation"] for row in output} >= {"revoke", "revise"}:
        raise ValueError("training split needs at least one revoke and one revise example")
    return output


def _few_shot_messages(item: dict[str, Any], examples: list[dict[str, Any]]) -> list[dict[str, str]]:
    messages = update_prompt(item)
    lines = [
        f"- {row['operation']}: {row['text_private']}"
        for row in examples
    ]
    messages[-1] = {
        **messages[-1],
        "content": messages[-1]["content"]
        + "\nNatural examples from a disjoint training split:\n"
        + "\n".join(lines)
        + "\nFollow the examples' style without copying their content.",
    }
    return messages


def _candidate_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        item
        for item in items
        if item.get("operation") in {"revoke", "revise"} and item.get("ambiguity") != "L0"
    ]


def _generate(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

    items = _candidate_items(_read_jsonl(args.items))
    real = _real_rows(_read_jsonl(args.candidates), _read_jsonl(args.classified))
    train_ids, test_ids = _split_base_ids(
        {row["base_id"] for row in real} | {item["base_id"] for item in items},
        args.test_fraction,
        args.seed,
    )
    examples = _training_examples(real, train_ids, args.seed)
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    resolved: dict[str, str] = {}
    attempts = Counter()
    validation_failures = Counter()
    for round_index in range(args.max_attempts):
        pending = [item for item in items if item["item_id"] not in resolved]
        if not pending:
            break
        jobs = [
            {
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "operation": item["operation"],
                "ambiguity": item["ambiguity"],
                "messages": _few_shot_messages(item, examples),
            }
            for item in pending
        ]
        results = provider.generate(
            jobs,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed + round_index,
        )
        for item, result in zip(pending, results, strict=True):
            attempts[item["item_id"]] += 1
            validation = validate_update(item, result.text.strip())
            if validation["valid"]:
                resolved[item["item_id"]] = result.text.strip()
            else:
                validation_failures[f"round_{round_index + 1}"] += 1
    rows = [
        {
            "item_id": item["item_id"],
            "base_id": item["base_id"],
            "operation": item["operation"],
            "ambiguity": item["ambiguity"],
            "generated_update_private": resolved[item["item_id"]],
            "attempts": attempts[item["item_id"]],
        }
        for item in items
        if item["item_id"] in resolved
    ]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(args.out / "q6_generated_private.jsonl", rows)
    examples_payload = {
        "train_base_dialogues": len(train_ids),
        "test_base_dialogues": len(test_ids),
        "train_base_ids_private": sorted(train_ids),
        "test_base_ids_private": sorted(test_ids),
        "examples_private": examples,
    }
    (args.out / "q6_examples_private.json").write_text(
        json.dumps(examples_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.chmod(args.out / "q6_examples_private.json", 0o600)
    lengths = [len(words(row["generated_update_private"])) for row in rows]
    report = {
        "input_items": len(items),
        "generated_items": len(rows),
        "validation_failures": dict(validation_failures),
        "train_base_dialogues": len(train_ids),
        "test_base_dialogues": len(test_ids),
        "training_examples": dict(Counter(row["operation"] for row in examples)),
        "generated_length": {
            "mean_words": statistics.fmean(lengths) if lengths else None,
            "median_words": statistics.median(lengths) if lengths else None,
        },
    }
    (args.out / "q6_generation_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def _length_summary(texts: list[str]) -> dict[str, float | int]:
    lengths = [len(words(text)) for text in texts]
    return {
        "n": len(lengths),
        "mean_words": statistics.fmean(lengths),
        "median_words": statistics.median(lengths),
        "min_words": min(lengths),
        "max_words": max(lengths),
    }


def _fit_logistic(x: np.ndarray, y: np.ndarray, epochs: int = 500):
    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(epochs):
        probabilities = 1 / (1 + np.exp(-np.clip(x @ weights + bias, -30, 30)))
        errors = probabilities - y
        weights -= 0.05 * (x.T @ errors / len(x) + 1e-4 * weights)
        bias -= 0.05 * float(errors.mean())
    return weights, bias


def _mean_pool(last_hidden, mask):
    expanded = mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1)


def _embed(texts: list[str], model, tokenizer, batch_size: int) -> np.ndarray:
    import torch

    output = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            output.append(_mean_pool(hidden, encoded["attention_mask"]).float().cpu().numpy())
    return np.vstack(output)


def _score(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    generated = _read_jsonl(args.generated)
    real = _real_rows(_read_jsonl(args.candidates), _read_jsonl(args.classified))
    split_path = args.generated.parent / "q6_examples_private.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    real_train_ids = set(split["train_base_ids_private"])
    real_test_ids = set(split["test_base_ids_private"])
    gen_train_ids, gen_test_ids = real_train_ids, real_test_ids
    rng = random.Random(args.seed + 2)

    def equal_split(rows, train_ids, test_ids):
        train_values = [row for row in rows if row["base_id"] in train_ids]
        test_values = [row for row in rows if row["base_id"] in test_ids]
        count = min(len(train_values), len(test_values))
        if count < 2:
            raise ValueError("each dialogue split needs at least two examples")
        return (
            rng.sample(train_values, count),
            rng.sample(test_values, count),
        )

    real_train, real_test = equal_split(real, real_train_ids, real_test_ids)
    generated_train, generated_test = equal_split(generated, gen_train_ids, gen_test_ids)
    count = min(len(real_train), len(generated_train), len(real_test), len(generated_test))
    real_train = rng.sample(real_train, count)
    generated_train = rng.sample(generated_train, count)
    real_test = rng.sample(real_test, count)
    generated_test = rng.sample(generated_test, count)
    real_train_text = [row["text_private"] for row in real_train]
    generated_train_text = [row["generated_update_private"] for row in generated_train]
    real_test_text = [row["text_private"] for row in real_test]
    generated_test_text = [row["generated_update_private"] for row in generated_test]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    train_texts = real_train_text + generated_train_text
    test_texts = real_test_text + generated_test_text
    train_embeddings = _embed(train_texts, model.model, tokenizer, args.batch_size)
    test_embeddings = _embed(test_texts, model.model, tokenizer, args.batch_size)
    mean = train_embeddings.mean(axis=0)
    scale = train_embeddings.std(axis=0)
    scale[scale == 0] = 1
    train_x = (train_embeddings - mean) / scale
    test_x = (test_embeddings - mean) / scale
    train_y = np.asarray([1] * len(real_train_text) + [0] * len(generated_train_text), dtype=np.float64)
    test_y = [1] * len(real_test_text) + [0] * len(generated_test_text)
    weights, bias = _fit_logistic(train_x, train_y)
    test_scores = (test_x @ weights + bias).tolist()
    report = {
        "samples_per_class": {
            "train": count,
            "test": count,
        },
        "base_dialogues": {
            "real_train": len({row["base_id"] for row in real_train}),
            "real_test": len({row["base_id"] for row in real_test}),
            "generated_train": len({row["base_id"] for row in generated_train}),
            "generated_test": len({row["base_id"] for row in generated_test}),
        },
        "auc": binary_auc(test_y, test_scores),
        "length_distribution": {
            "real_test": _length_summary(real_test_text),
            "generated_test": _length_summary(generated_test_text),
        },
        "split": "base dialogue IDs are disjoint across the combined real/generated train and test sets",
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "q6_realism_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def run(args: argparse.Namespace) -> int:
    return _generate(args) if args.phase == "generate" else _score(args)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("generate", "score"), required=True)
    parser.add_argument("--items", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--classified", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.phase == "generate" and args.items is None:
        parser.error("--items is required for generate")
    if args.phase == "score" and args.generated is None:
        parser.error("--generated is required for score")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
