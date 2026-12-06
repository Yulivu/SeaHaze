"""Aggregation, bootstrap intervals, judge agreement, and twin analysis."""

from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any


def bootstrap_mean_ci(
    per_dialogue: Iterable[Iterable[float]],
    *,
    draws: int = 2_000,
    seed: int = 20261207,
) -> dict[str, float | int]:
    groups = []
    for values in per_dialogue:
        group = list(values)
        if group:
            groups.append(group)
    if not groups:
        raise ValueError("bootstrap requires non-empty dialogue groups")
    rng = random.Random(seed)
    estimates = []
    for _ in range(draws):
        sampled = [groups[rng.randrange(len(groups))] for _ in groups]
        estimates.append(statistics.fmean(value for group in sampled for value in group))
    estimates.sort()
    point = statistics.fmean(value for group in groups for value in group)
    return {
        "mean": point,
        "ci_low": estimates[int(0.025 * (draws - 1))],
        "ci_high": estimates[int(0.975 * (draws - 1))],
        "base_dialogues": len(groups),
        "items": sum(len(group) for group in groups),
    }


def paired_by_base(
    rows: Iterable[dict[str, Any]],
    *,
    left_condition: str,
    right_condition: str,
    metric: str = "gated_correct",
    draws: int = 2_000,
    seed: int = 20261207,
) -> dict[str, float | int] | None:
    keyed = {(str(row["item_id"]), str(row["condition"])): row for row in rows}
    by_base: dict[str, list[float]] = defaultdict(list)
    for (item_id, condition), left in keyed.items():
        if condition != left_condition:
            continue
        right = keyed.get((item_id, right_condition))
        if right is None:
            continue
        by_base[str(left["base_id"])].append(float(left.get(metric, 0)) - float(right.get(metric, 0)))
    if not by_base:
        return None
    return bootstrap_mean_ci(by_base.values(), draws=draws, seed=seed)


def summarize_rows(rows: Iterable[dict[str, Any]], dimension: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(dimension, "unknown"))].append(row)
    output = {}
    for value, selected in sorted(grouped.items()):
        word_counts = [int(row.get("word_count", 0)) for row in selected]
        output[value] = {
            "n": len(selected),
            "raw_score": statistics.fmean(float(row.get("raw_correct", False)) for row in selected),
            "gated_score": statistics.fmean(float(row.get("gated_correct", False)) for row in selected),
            "invalid_rate": statistics.fmean(float(not row.get("valid", False)) for row in selected),
            "median_words": statistics.median(word_counts) if word_counts else None,
        }
    return output


def invalid_reason_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("invalid_reason")) for row in rows if not row.get("valid", False)))


def fleiss_kappa(ratings: list[list[int]]) -> float:
    """Return Fleiss kappa for equal-length non-empty binary/multiclass ratings."""
    if not ratings:
        raise ValueError("ratings are empty")
    item_count = len(ratings)
    rating_count = len(ratings[0])
    if rating_count < 2 or any(len(row) != rating_count for row in ratings):
        raise ValueError("ratings must have the same length of at least two")
    categories = sorted({value for row in ratings for value in row})
    category_index = {value: index for index, value in enumerate(categories)}
    observed = []
    totals = [0] * len(categories)
    for row in ratings:
        counts = [0] * len(categories)
        for value in row:
            index = category_index[value]
            counts[index] += 1
            totals[index] += 1
        observed.append((sum(count * count for count in counts) - rating_count) / (rating_count * (rating_count - 1)))
    mean_observed = statistics.fmean(observed)
    total_ratings = item_count * rating_count
    expected = sum((total / total_ratings) ** 2 for total in totals)
    if expected == 1:
        return 1.0
    return (mean_observed - expected) / (1 - expected)


def pairwise_agreement(judges: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    names = sorted(judges)
    output = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            common = sorted(set(judges[left]) & set(judges[right]))
            if not common:
                continue
            matches = sum(judges[left][item] == judges[right][item] for item in common)
            output[f"{left}:{right}"] = {
                "matches": matches,
                "items": len(common),
                "agreement": matches / len(common),
            }
    return output


def binary_auc(labels: list[int], scores: list[float]) -> float:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty and equal length")
    positives = sum(label == 1 for label in labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUC needs both positive and negative labels")
    pairs = sorted(zip(scores, labels, strict=True), key=lambda pair: pair[0])
    positive_rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        average_rank = (rank + rank + (end - index) - 1) / 2
        positive_rank_sum += average_rank * sum(label for _score, label in pairs[index:end])
        rank += end - index
        index = end
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def twin_differences(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    keyed = {(str(row["item_id"]), str(row["condition"])): row for row in rows}
    output = []
    for row in rows:
        twin_id = row.get("twin_item_id")
        if not twin_id:
            continue
        twin = keyed.get((str(twin_id), str(row["condition"])))
        if twin is None:
            continue
        output.append(
            {
                **{
                    key: row.get(key)
                    for key in (
                        "item_id",
                        "base_id",
                        "condition",
                        "reset_type",
                        "operation",
                        "ambiguity",
                    )
                },
                "twin_difference": float(twin.get("gated_correct", 0)) - float(row.get("gated_correct", 0)),
            }
        )
    return output
