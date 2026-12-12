"""Plan locator-to-v4/CICM end-to-end runs, including keep items on none."""

from __future__ import annotations

CHANGED = {"revoke", "revise", "mention"}
SWITCH_KIND_PROMPT = ('Earlier rule: {rule}\n'
                      'Later user message: "{update}"\n'
                      'Does the later message cancel the rule without a replacement, or replace it with a new value? '
                      'Reply CANCEL or REPLACE only. If neither is clear, reply UNKNOWN.')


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
    """Classify only the located rule and message; UNKNOWN never becomes replace."""
    if locate_row is None:
        return None
    prompt = SWITCH_KIND_PROMPT.format(rule=locate_row["rule"], update=locate_row["update"])
    answer = classify(prompt)
    if not isinstance(answer, str):
        return None
    return {"CANCEL": "revoke", "REPLACE": "replace"}.get(answer.strip().upper())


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
