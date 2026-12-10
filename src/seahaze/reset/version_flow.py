"""P10 Version Flow diagnostics and graph arithmetic."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


def excess_attention(
    attention: Mapping[int, Mapping[int, float]],
    update_index: int,
    target_index: int,
    user_indices: Iterable[int],
) -> float:
    """Subtract the median attention other later messages give this target."""
    user_indices = [int(value) for value in user_indices]
    if target_index >= update_index:
        raise ValueError("target must be earlier than update")
    peers = [
        float(attention[index].get(target_index, 0.0))
        for index in user_indices
        if index > target_index and index != update_index
    ]
    median = statistics.median(peers) if peers else 0.0
    return max(0.0, float(attention[update_index].get(target_index, 0.0)) - median)


def excess_vector(
    attention: Mapping[int, Mapping[int, float]],
    update_index: int,
    user_indices: Iterable[int],
) -> dict[int, float]:
    user_indices = [int(value) for value in user_indices]
    return {
        target: excess_attention(attention, update_index, target, user_indices)
        for target in user_indices
        if target < update_index
    }


def select_edge(
    scores: Mapping[int, float],
) -> tuple[int | None, float, float]:
    """Return target, confidence, and total excess mass."""
    positive = {int(index): max(0.0, float(value)) for index, value in scores.items()}
    total = sum(positive.values())
    if total <= 0:
        return None, 0.0, 0.0
    target = min(
        positive,
        key=lambda index: (-positive[index], index),
    )
    return target, positive[target] / total, total


def sigmoid(value: float) -> float:
    value = float(value)
    if value >= 0:
        term = math.exp(-value)
        return 1.0 / (1.0 + term)
    term = math.exp(value)
    return term / (1.0 + term)


def quantiles(values: Iterable[float]) -> dict[str, float | int | None]:
    values = sorted(float(value) for value in values)
    if not values:
        return {
            "n": 0,
            "mean": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
        }

    def point(probability: float) -> float:
        return values[round(probability * (len(values) - 1))]

    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "p10": point(0.10),
        "p25": point(0.25),
        "p50": point(0.50),
        "p75": point(0.75),
        "p90": point(0.90),
    }


def recall_by(rows: Iterable[dict[str, Any]], prediction_key: str, dimension: str | None = None):
    rows = list(rows)
    if dimension is None:
        matched = sum(int(row[prediction_key] == row["truth_target"]) for row in rows)
        return {
            "n": len(rows),
            "matched": matched,
            "recall": matched / len(rows) if rows else None,
        }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(dimension, "unknown"))].append(row)
    return {
        value: recall_by(selected, prediction_key)
        for value, selected in sorted(grouped.items())
    }

