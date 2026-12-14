"""Plan locator-to-v4/CICM end-to-end runs, including keep items on none."""

from __future__ import annotations

import math

from seahaze.reset.list_locator import build_jobs, threshold_for

CHANGED = {"revoke", "revise", "mention"}
SWITCH_KIND_PROMPT = ('Earlier rule: {rule}\n'
                      'Later user message: "{update}"\n'
                      'Does the later message cancel the rule without a replacement, or replace it with a new value? '
                      'Reply with one word: CANCEL, REPLACE or UNKNOWN.')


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


def history_jobs(messages, p_y_by_message):
    """Drop the final probe; map user-only locator indices to full message indices."""
    if (not isinstance(messages, list) or not messages or messages[-1].get("role") != "user"
            or not isinstance(p_y_by_message, dict)):
        raise ValueError("messages and per-user detector scores required")
    indices = [i for i, message in enumerate(messages[:-1]) if message.get("role") == "user"]
    if set(p_y_by_message) != set(indices):
        raise ValueError("detector score coverage must match all non-probe user messages")
    texts = [messages[index]["content"] for index in indices]
    jobs = build_jobs(texts, [p_y_by_message[index] for index in indices])
    return jobs, indices


def map_prediction(best, user_indices):
    if best is None:
        return None
    old, update = best["old_index"], best["update_index"]
    if (any(type(index) is not int or index < 0 for index in user_indices)
            or any(a >= b for a, b in zip(user_indices, user_indices[1:], strict=False))
            or type(old) is not int or type(update) is not int
            or not 0 <= old < update < len(user_indices)):
        raise ValueError("invalid user-only prediction")
    return {**best, "old_index": user_indices[old], "update_index": user_indices[update]}


def crossfit_predictions(rows):
    """Freeze opposite-fold thresholds without accepting gold position fields."""
    from scripts.reset_pair_report import split_bases

    required = {"item_id", "base_id", "operation", "best"}
    if (not rows or any(set(row) != required for row in rows)
            or len({row["item_id"] for row in rows}) != len(rows)
            or any(not isinstance(row["item_id"], str) or not row["item_id"]
                   or not isinstance(row["base_id"], str) or not row["base_id"]
                   or row["operation"] not in {"revoke", "revise", "mention", "keep", "control"}
                   or (row["best"] is not None and (not isinstance(row["best"], dict)
                       or not set(row["best"]).issubset({"old_index", "update_index", "confidence", "probabilities"})
                       or isinstance(row["best"].get("confidence"), bool)
                       or not isinstance(row["best"].get("confidence"), (float, int))
                       or not math.isfinite(row["best"]["confidence"])
                       or not 0 <= row["best"]["confidence"] <= 1)) for row in rows)):
        raise ValueError("prediction rows must be unique and contain no gold fields")
    folds = split_bases(rows)
    thresholds = {fold: threshold_for([row for row in rows if folds[row["base_id"]] != fold])
                  for fold in (0, 1)}
    return [{**row, "fold": folds[row["base_id"]], "threshold": thresholds[folds[row["base_id"]]],
             "accepted": bool(row["best"] is not None
                              and row["best"]["confidence"] >= thresholds[folds[row["base_id"]]])}
            for row in rows]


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
