"""Plan locator-to-v4/CICM end-to-end runs, including keep items on none."""

from __future__ import annotations

CHANGED = {"revoke", "revise", "mention"}


def plan(items, *, changed_conditions=("none", "v4-selected", "CICM-selected")):
    rows = []
    for item in items:
        conditions = changed_conditions if item["operation"] in CHANGED else ("none",)
        rows.append({"item_id": item["item_id"], "operation": item["operation"],
                     "conditions": list(conditions)})
    if not rows:
        raise ValueError("empty item plan")
    return rows


def run(plan_rows, locate, generate, score):
    """locate(item) -> selected pair; generate(item, condition, pair) -> reply."""
    output = []
    for row in plan_rows:
        pair = locate(row) if row["operation"] in CHANGED else None
        for condition in row["conditions"]:
            reply = generate(row, condition, pair)
            output.append({"item_id": row["item_id"], "condition": condition,
                           "pair": pair, **score(reply)})
    return output
