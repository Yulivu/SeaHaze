"""Sentence-embedding authenticity classifier for generated updating messages."""

from __future__ import annotations

import random

import numpy as np

from seahaze.reset.metrics import binary_auc


def _split(labels: list[int], test_fraction: float, seed: int):
    rng = random.Random(seed)
    train, test = [], []
    for label in (0, 1):
        indices = [index for index, value in enumerate(labels) if value == label]
        rng.shuffle(indices)
        test_count = max(1, round(len(indices) * test_fraction))
        test.extend(indices[:test_count])
        train.extend(indices[test_count:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def _fit_logistic(x: np.ndarray, y: np.ndarray, *, epochs: int = 500, learning_rate: float = 0.05):
    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(epochs):
        logits = x @ weights + bias
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        errors = probabilities - y
        weights -= learning_rate * (x.T @ errors / len(x) + 1e-4 * weights)
        bias -= learning_rate * float(errors.mean())
    return weights, bias


def embedding_authenticity_auc(
    real_embeddings: list[list[float]] | np.ndarray,
    generated_embeddings: list[list[float]] | np.ndarray,
    *,
    test_fraction: float = 0.3,
    seed: int = 20261207,
) -> dict[str, float | int]:
    real = np.asarray(real_embeddings, dtype=np.float64)
    generated = np.asarray(generated_embeddings, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1]:
        raise ValueError("embeddings must be equal-width matrices")
    if len(real) < 2 or len(generated) < 2:
        raise ValueError("at least two examples per class are required")
    x = np.vstack([real, generated])
    y = np.asarray([1] * len(real) + [0] * len(generated), dtype=np.float64)
    train, test = _split(y.astype(int).tolist(), test_fraction, seed)
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    scale[scale == 0] = 1
    x_scaled = (x - mean) / scale
    weights, bias = _fit_logistic(x_scaled[train], y[train])
    scores = (x_scaled[test] @ weights + bias).tolist()
    labels = [int(value) for value in y[test]]
    return {
        "auc": binary_auc(labels, scores),
        "train_items": len(train),
        "test_items": len(test),
        "dimensions": int(x.shape[1]),
    }
