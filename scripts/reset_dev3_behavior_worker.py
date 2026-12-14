"""Resumable behavior generation; model construction and run identity belong to caller.

Only raw outputs are checkpointed. Summaries are recomputed from every saved
response, not from the current invocation. No synthetic provider is selected.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts.reset_locator_e2e import CHANGED
from scripts.reset_p7_eight_main import valid_output
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict
from seahaze.reset.noninterference import score_noninterference
from seahaze.reset.private_checkpoints import digest

SELECTED = ("none", "v4-selected", "CICM-selected")
GIVEN = ("none", "v4-given", "CICM-extended-given")


def conditions(item, mode):
    if mode == "noninterference":
        return GIVEN
    if mode == "selected":
        if item.get("operation") not in CHANGED | {"keep", "control"}:
            raise ValueError("invalid behavior operation")
        return SELECTED if item["operation"] in CHANGED else ("none",)
    raise ValueError("unknown behavior mode")


def key(item_id, condition):
    return digest([item_id, condition])


def keys(items, mode):
    ids = [item.get("item_id") for item in items]
    if (not ids or any(not isinstance(value, str) or not value for value in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("behavior items must have distinct IDs")
    return [key(item["item_id"], condition) for item in items for condition in conditions(item, mode)]


def input_digest(items, mode, predictions=None):
    return digest({"items": items, "mode": mode, "predictions": predictions})


def _payload(item, mode, predictions):
    if mode == "noninterference":
        return item
    row = predictions[item["item_id"]]
    if type(row.get("accepted")) is not bool:
        raise ValueError("prediction acceptance not frozen")
    best = row.get("best")
    if row["accepted"]:
        if not isinstance(best, dict):
            raise ValueError("accepted prediction has no pair")
        pair = {name: best[name] for name in ("old_index", "update_index")}
    else:
        pair = None
    return {"messages": item["messages"], "predicted_pair": pair}


def _score(item, mode, reply):
    if mode == "noninterference":
        return score_noninterference(item, reply)
    from dataclasses import asdict

    return asdict(score_reply(reply, setting_spec_from_dict(item["setting"])))


def summarize(items, mode, rows):
    groups = defaultdict(Counter)
    for item in items:
        scores = {}
        for condition in conditions(item, mode):
            row = rows.get(key(item["item_id"], condition))
            group = groups[f'R{item["r_count"]}:{item["operation"]}:{condition}']
            group["total"] += 1
            if row is None:
                group["missing"] += 1
                continue
            if (not isinstance(row, dict) or set(row) != {"item_id", "condition", "output_ids", "reply", "metadata"}
                    or row["item_id"] != item["item_id"] or row["condition"] != condition):
                raise ValueError("behavior checkpoint content mismatch")
            valid_output(row["output_ids"], row["reply"])
            score = _score(item, mode, row["reply"])
            group["completed"] += 1
            group["correct"] += int(score["gated_correct"])
            group["invalid"] += int(not score["valid"])
            scores[condition] = score["gated_correct"]
        if "none" in scores:
            for condition in conditions(item, mode)[1:]:
                if condition in scores:
                    group = groups[f'R{item["r_count"]}:{item["operation"]}:{condition}']
                    group["paired"] += 1
                    group["paired_loss"] += int(scores["none"] and not scores[condition])
                    group["paired_recovery"] += int(not scores["none"] and scores[condition])
    return {"mode": mode, "primary_metric": "gated_correct",
            "groups": {name: dict(counts) for name, counts in sorted(groups.items())}}


def run(items, mode, store, backend_factory, *, predictions=None, check=lambda: None, close_backend=True):
    """Run missing item/conditions only; caller owns provenance and GPU guards."""
    expected = keys(items, mode)
    if (store.keys != expected or not isinstance(store.identity, dict)
            or store.identity.get("input_sha256") != input_digest(items, mode, predictions)):
        raise ValueError("behavior checkpoint identity or coverage mismatch")
    if mode == "selected" and (not isinstance(predictions, dict)
                               or set(predictions) != {item["item_id"] for item in items}):
        raise ValueError("frozen predictions must cover all items")
    rows = store.load()
    before = summarize(items, mode, rows)
    report = store.report()
    if report is not None and (len(rows) != len(expected) or report != before):
        raise ValueError("behavior report conflicts with checkpoints")
    if len(rows) == len(expected):
        if report is None:
            store.save_report(before)
        return before
    check()
    backend = backend_factory()
    try:
        for item in items:
            needed = conditions(item, mode)
            if all(key(item["item_id"], c) in rows for c in needed):
                continue
            check()
            try:
                backend.prepare(_payload(item, mode, predictions))
                metadata = backend.checkpoint_metadata() if hasattr(backend, "checkpoint_metadata") else None
                for condition in needed:
                    row_key = key(item["item_id"], condition)
                    if row_key in rows:
                        if rows[row_key]["metadata"] != metadata:
                            raise ValueError("resumed behavior intervention differs")
                        continue
                    check()
                    ids, reply = backend.generate(condition)
                    valid_output(ids, reply)
                    check()
                    row = {"item_id": item["item_id"], "condition": condition,
                           "output_ids": ids, "reply": reply, "metadata": metadata}
                    store.save(row_key, row)
                    rows[row_key] = row
            finally:
                backend.finish_item()
    finally:
        if close_backend:
            backend.close()
    rows = store.load()
    if len(rows) != len(expected):
        raise ValueError("incomplete behavior coverage")
    report = summarize(items, mode, rows)
    store.save_report(report)
    return report
