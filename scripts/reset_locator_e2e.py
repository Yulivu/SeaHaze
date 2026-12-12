"""Plan locator-to-v4/CICM end-to-end runs, including keep items on none."""

from __future__ import annotations

CHANGED = {"revoke", "revise", "mention"}


def plan(items, *, changed_conditions=("none", "v4-selected", "CICM-selected")):
    rows = []
    for item in items:
        conditions = changed_conditions if item["operation"] in CHANGED else ("none",)
        rows.append({"item_id": item["item_id"], "operation": item["operation"],
                     "conditions": list(conditions), "locate": True})
    if not rows:
        raise ValueError("empty item plan")
    return rows


def switch_kind(locate_row, classify):
    """Closed question after locating: revoke or replace; no gold operation."""
    if locate_row is None:
        return None
    return "revoke" if classify(locate_row) else "replace"


def run(plan_rows, locate, generate, score):
    """locate(item) -> selected pair; generate(item, condition, pair) -> reply."""
    output = []
    for row in plan_rows:
        pair = locate(row)
        for condition in row["conditions"]:
            reply = generate(row, condition, pair)
            output.append({"item_id": row["item_id"], "condition": condition,
                           "pair": pair, **score(reply)})
    return output
