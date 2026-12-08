#!/usr/bin/env python3
"""CPU diagnostics for the ReSet authenticity classifier."""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from seahaze.reset.checks import words
from seahaze.reset.metrics import binary_auc


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _samples(items, candidates, classified, max_per_class, seed):
    generated = []
    for item in items:
        if item.get("operation") not in {"revoke", "revise"} or item.get("ambiguity") == "L0":
            continue
        index = item.get("positions", {}).get("update_message_index")
        if index is not None:
            generated.append(str(item["messages"][int(index)]["content"]))
    classifications = {
        str(row["item_id"]): row
        for row in classified
        if str(row.get("category")) == "C" and str(row.get("change_kind")) in {"revoke", "revise"}
    }
    real = [
        str(row["text_private"])
        for row in candidates
        if str(row["item_id"]) in classifications
    ]
    count = min(max_per_class, len(real), len(generated))
    rng = random.Random(seed)
    return (
        [real[index] for index in sorted(rng.sample(range(len(real)), count))],
        [generated[index] for index in sorted(rng.sample(range(len(generated)), count))],
    )


def _fit_logistic(x: np.ndarray, y: np.ndarray, epochs: int = 350):
    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(epochs):
        logits = x @ weights + bias
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        errors = probabilities - y
        weights -= 0.05 * (x.T @ errors / len(x) + 1e-4 * weights)
        bias -= 0.05 * float(errors.mean())
    return weights, bias


def _length_matched_auc(real, generated, seed):
    rng = random.Random(seed)
    by_length_real = {}
    by_length_generated = {}
    for text in real:
        by_length_real.setdefault(len(words(text)), []).append(text)
    for text in generated:
        by_length_generated.setdefault(len(words(text)), []).append(text)
    selected_real = []
    selected_generated = []
    for length in sorted(set(by_length_real) & set(by_length_generated)):
        count = min(len(by_length_real[length]), len(by_length_generated[length]))
        selected_real.extend(rng.sample(by_length_real[length], count))
        selected_generated.extend(rng.sample(by_length_generated[length], count))
    labels = [1] * len(selected_real) + [0] * len(selected_generated)
    scores = [len(words(text)) for text in selected_real + selected_generated]
    return {
        "n": len(labels),
        "real": len(selected_real),
        "generated": len(selected_generated),
        "auc": binary_auc(labels, scores),
    }


def _word_feature_diagnostics(real, generated, top_n=20):
    texts = real + generated
    labels = np.asarray([1.0] * len(real) + [0.0] * len(generated))
    tokenized = [re.findall(r"[a-z]+", text.lower()) for text in texts]
    counts = Counter(token for row in tokenized for token in set(row))
    minimum = max(3, int(0.03 * len(texts)))
    vocabulary = sorted(token for token, count in counts.items() if count >= minimum)
    index = {token: position for position, token in enumerate(vocabulary)}
    matrix = np.zeros((len(texts), len(vocabulary)), dtype=np.float64)
    for row_index, row in enumerate(tokenized):
        for token in set(row):
            if token in index:
                matrix[row_index, index[token]] = 1
    weights, _bias = _fit_logistic(matrix, labels)
    ranked = sorted(
        ((float(weight), token) for token, weight in zip(vocabulary, weights, strict=True)),
        key=lambda item: abs(item[0]),
        reverse=True,
    )[:top_n]
    return {
        "vocabulary_size": len(vocabulary),
        "minimum_document_frequency": minimum,
        "top_features": [
            {"feature": token, "weight": weight, "direction": "real" if weight > 0 else "generated"}
            for weight, token in ranked
        ],
    }


def run(args) -> int:
    items = _read_jsonl(args.items)
    candidates = _read_jsonl(args.candidates)
    classified = _read_jsonl(args.classified)
    real, generated = _samples(
        items,
        candidates,
        classified,
        args.max_per_class,
        args.seed,
    )
    real_lengths = [len(words(text)) for text in real]
    generated_lengths = [len(words(text)) for text in generated]
    report = {
        "samples": {"real": len(real), "generated": len(generated)},
        "length_distribution": {
            "real": {
                "median": statistics.median(real_lengths),
                "mean": statistics.fmean(real_lengths),
            },
            "generated": {
                "median": statistics.median(generated_lengths),
                "mean": statistics.fmean(generated_lengths),
            },
        },
        "length_only_auc": binary_auc(
            [1] * len(real) + [0] * len(generated),
            real_lengths + generated_lengths,
        ),
        "length_matched": _length_matched_auc(real, generated, args.seed),
        "word_features": _word_feature_diagnostics(real, generated),
        "note": (
            "The original 1.000 AUC used Qwen hidden-state embeddings; "
            "these are length and lexical diagnostics only."
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "c2_realism_diagnostics.json").write_text(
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
    parser.add_argument("--max-per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
