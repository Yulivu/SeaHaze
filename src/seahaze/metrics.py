from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def bootstrap_proportion(
    values: Sequence[bool],
    *,
    samples: int = 1_000,
    seed: int = 20261122,
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"n": 0, "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, array.size, size=(samples, array.size))
    means = array[draws].mean(axis=1)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
    }


def bootstrap_mean(
    values: Sequence[float],
    *,
    samples: int = 1_000,
    seed: int = 20261122,
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"n": 0, "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, array.size, size=(samples, array.size))
    means = array[draws].mean(axis=1)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
    }


def paired_bootstrap_difference(
    left: Sequence[float],
    right: Sequence[float],
    *,
    samples: int = 1_000,
    seed: int = 20261122,
) -> dict[str, float | int]:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Paired values must be equal-length vectors")
    if not a.size:
        return {"n": 0, "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, a.size, size=(samples, a.size))
    differences = (a[indexes] - b[indexes]).mean(axis=1)
    return {
        "n": int(a.size),
        "mean": float((a - b).mean()),
        "low": float(np.quantile(differences, 0.025)),
        "high": float(np.quantile(differences, 0.975)),
    }


def ratio_bootstrap(
    method_sums: Sequence[float],
    full_sums: Sequence[float],
    *,
    samples: int = 1_000,
    seed: int = 20261122,
) -> dict[str, float | int]:
    a = np.asarray(method_sums, dtype=float)
    b = np.asarray(full_sums, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Ratio sums must be equal-length vectors")
    if not a.size or float(b.sum()) == 0:
        return {"n": int(a.size), "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(samples):
        indexes = rng.integers(0, a.size, size=a.size)
        denominator = b[indexes].sum()
        ratios.append(float(a[indexes].sum() / denominator) if denominator else float("nan"))
    finite = np.asarray(ratios, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {"n": int(a.size), "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    return {
        "n": int(a.size),
        "mean": float(a.sum() / b.sum()),
        "low": float(np.quantile(finite, 0.025)),
        "high": float(np.quantile(finite, 0.975)),
    }


def quartiles(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=float)
    if not array.size:
        return {"n": 0, "q1": float("nan"), "median": float("nan"), "q3": float("nan")}
    return {
        "n": int(array.size),
        "q1": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.5)),
        "q3": float(np.quantile(array, 0.75)),
    }
