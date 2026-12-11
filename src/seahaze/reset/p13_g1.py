"""Fail-closed P13 G1 decision on complete full-length, paired evidence."""

from __future__ import annotations

from collections import Counter

from seahaze.reset.metrics import paired_by_base

VARIANTS = ("SA-1", "SA-2", "SA-3")
SPOTLIGHTS = ("SpotLight-0.1", "SpotLight-0.2", "SpotLight-0.3", "SpotLight-0.4")


def evaluate_g1(rows, conditions, *, expected_items, draws=2000, seed=20261209):
    """Evaluate only complete full-length changed-item rows and dual votes.

    Invalid and repetition rates are checked separately against v4. An
    unparseable relevance vote is not treated as a negative or a pass.
    """
    rows, conditions = list(rows), tuple(conditions)
    if (type(expected_items) is not int or expected_items < 1 or type(draws) is not int or draws < 1
            or len(set(conditions)) != len(conditions)
            or not {"none", "v4-given", *VARIANTS, *SPOTLIGHTS}.issubset(conditions)):
        raise ValueError("invalid P13 G1 configuration")
    keyed, item_metadata = {}, {}
    for row in rows:
        item, condition = row.get("item_id"), row.get("condition")
        if (not isinstance(item, str) or not item or condition not in conditions
                or not isinstance(row.get("base_id"), str) or not row["base_id"]
                or row.get("operation") not in {"revoke", "revise"}
                or row.get("length") != "full_256"
                or any(type(row.get(k)) is not bool for k in
                       ("valid", "gated_correct", "repeat_degenerate", "qwen_yes", "gemma_yes"))
                or (not row["valid"] and row["gated_correct"])
                or (row["repeat_degenerate"] and row["valid"])):
            raise ValueError("invalid or unjudged P13 G1 row")
        key = item, condition
        if key in keyed:
            raise ValueError("duplicate P13 G1 row")
        metadata = row["base_id"], row["operation"]
        if item in item_metadata and item_metadata[item] != metadata:
            raise ValueError("P13 G1 item provenance differs across conditions")
        item_metadata[item] = metadata
        keyed[key] = row
    if (len(item_metadata) != expected_items
            or set(keyed) != {(item, condition) for item in item_metadata for condition in conditions}):
        raise ValueError("P13 G1 paired coverage incomplete")
    counts = {condition: Counter({"correct": 0, "invalid": 0, "repeat": 0, "relevant": 0})
              for condition in conditions}
    for (_, condition), row in keyed.items():
        count = counts[condition]
        count["correct"] += row["gated_correct"]
        count["invalid"] += not row["valid"]
        count["repeat"] += row["repeat_degenerate"]
        count["relevant"] += row["qwen_yes"] and row["gemma_yes"]
    spotlight_best = max(counts[name]["correct"] for name in SPOTLIGHTS)
    spotlight_ties = [name for name in SPOTLIGHTS if counts[name]["correct"] == spotlight_best]
    representative = spotlight_ties[0] if len(spotlight_ties) == 1 else None
    reference = counts["v4-given"]
    results = {}
    for variant in VARIANTS:
        current = counts[variant]
        difference = current["correct"] - reference["correct"]
        paired = paired_by_base(rows, left_condition=variant, right_condition="v4-given",
                                draws=draws, seed=seed)
        gates = {
            "improvement_at_least_3_points": 100 * difference >= 3 * expected_items,
            "paired_lower_above_zero": paired is not None and paired["ci_low"] > 0,
            "invalid_at_most_v4_plus_1_point": 100 * (current["invalid"] - reference["invalid"]) <= expected_items,
            "repeat_at_most_v4_plus_1_point": 100 * (current["repeat"] - reference["repeat"]) <= expected_items,
            "relevance_at_least_v4_minus_3_points":
                100 * (reference["relevant"] - current["relevant"]) <= 3 * expected_items,
            "not_below_spotlight": current["correct"] >= spotlight_best,
        }
        results[variant] = {"counts": dict(current), "paired_vs_v4": paired,
                            "gates": gates, "pass": all(gates.values())}
    passing = [name for name in VARIANTS if results[name]["pass"]]
    winner = None
    if passing:
        best = max(counts[name]["correct"] for name in passing)
        near = [name for name in passing if 100 * (best - counts[name]["correct"]) < 2 * expected_items]
        winner = next(name for name in reversed(VARIANTS) if name in near)
    return {"items": expected_items, "spotlight_representative": representative,
            "spotlight_best_conditions": spotlight_ties,
            "counts": {name: dict(value) for name, value in counts.items()},
            "variants": results, "winner": winner, "pass": winner is not None}
