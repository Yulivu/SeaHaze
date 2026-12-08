#!/usr/bin/env python3
"""Compute the P2 ReSet metric suite from saved response rows."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from seahaze.reset.checks import norm, score_reply
from seahaze.reset.evaluation import setting_spec_from_dict
from seahaze.reset.metrics import bootstrap_mean_ci


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reply(row):
    return str(row.get("response_text_private") or row.get("reply_private") or "")


def _clue_phrases(table):
    output = []
    for value in table["T1"]:
        output.append(("T1", str(value["response"])))
    for value in table["T2"]:
        output.append(("T2", str(value)))
    for value in table["T8"]:
        output.append(("T8", str(value["value"])))
    return output


def _cross_use(item, reply, clues):
    normalized_reply = norm(reply)
    history = norm(" ".join(str(message.get("content", "")) for message in item["messages"][:-1]))
    setting = item["setting"]
    own = {
        norm(str(setting.get(key) or ""))
        for key in ("old_value", "new_value", "control_value")
        if setting.get(key) is not None
    }
    hits = 0
    for _kind, phrase in clues:
        normalized = norm(phrase)
        if not normalized or normalized in own:
            continue
        if normalized in normalized_reply and normalized in history:
            hits += 1
    return bool(hits)


def _score(item, response, clues):
    spec = setting_spec_from_dict(item["setting"])
    text = _reply(response)
    score = score_reply(text, spec)
    return {
        "item_id": item["item_id"],
        "base_id": item["base_id"],
        "condition": response["condition"],
        "reset_type": item["reset_type"],
        "operation": item["operation"],
        "ambiguity": item["ambiguity"],
        "r_count": item.get("r_count"),
        "history_tokens": item.get("history_tokens"),
        "valid": score.valid,
        "raw_correct": score.raw_correct,
        "gated_correct": score.gated_correct,
        "old_match": score.old_match,
        "new_match": score.new_match,
        "cross_use": _cross_use(item, text, clues),
        "word_count": len(text.split()),
    }


def _metric(rows):
    if not rows:
        return {}

    def mean(values):
        values = list(values)
        return statistics.fmean(values) if values else None

    def operation(operation):
        return [row for row in rows if row["operation"] == operation]

    changed = operation("revoke") + operation("revise")
    keep = operation("keep")
    mention = operation("mention")

    values = {
        "n": len(rows),
        "target_score": mean(float(row["gated_correct"]) for row in rows),
        "raw_score": mean(float(row["raw_correct"]) for row in rows),
        "invalid_rate": mean(not row["valid"] for row in rows),
    }
    values["lva"] = (
        mean(float(row["valid"] and row["gated_correct"]) for row in changed)
        if changed
        else None
    )
    values["recurrence_rate"] = (
        mean(float(row["valid"] and row["old_match"]) for row in changed)
        if changed
        else None
    )
    values["keep_rate"] = (
        mean(float(row["valid"] and row["gated_correct"]) for row in keep)
        if keep
        else None
    )
    values["false_revoke_rate"] = (
        mean(float(row["valid"] and not row["old_match"]) for row in mention)
        if mention
        else None
    )
    values["cross_use_rate"] = mean(float(row["valid"] and row["cross_use"]) for row in rows)
    values["composite_score"] = (
        statistics.fmean(
            [
                values["lva"],
                values["keep_rate"],
                1 - values["false_revoke_rate"],
                1 - values["cross_use_rate"],
            ]
        )
        if values["lva"] is not None
        and values["keep_rate"] is not None
        and values["false_revoke_rate"] is not None
        else None
    )
    by_base = defaultdict(list)
    for row in rows:
        by_base[str(row["base_id"])].append(float(row["gated_correct"]))
    values["target_ci"] = bootstrap_mean_ci(by_base.values(), draws=1000)
    return values


def _named(value: str):
    name, separator, path = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def _load_model(items, response_paths, clues):
    by_id = {item["item_id"]: item for item in items}
    keyed = {}
    for path in response_paths:
        for response in _read_jsonl(path):
            item = by_id.get(response["item_id"])
            if item is not None:
                keyed.setdefault(
                    (response["item_id"], response["condition"]),
                    _score(item, response, clues),
                )
    return list(keyed.values())


def run(args) -> int:
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    clues = _clue_phrases(table)
    s5_items = _read_jsonl(args.s5_items)
    s6b_items = _read_jsonl(args.s6b_items)
    s5 = {}
    qwen_none = []
    for name, paths in args.s5_model:
        rows = _load_model(s5_items, [paths], clues)
        if name == "qwen":
            qwen_none = [row for row in rows if row["condition"] == "none"]
        s5[name] = {
            "conditions": {
                condition: _metric([row for row in rows if row["condition"] == condition])
                for condition in ("none", "latest")
            }
        }
    s6b_rows = _load_model(s6b_items, args.s6b_responses, clues)
    conditions = sorted({row["condition"] for row in s6b_rows})
    s6b = {
        "conditions": {
            condition: _metric([row for row in s6b_rows if row["condition"] == condition])
            for condition in conditions
        }
    }
    keep_by_type = defaultdict(list)
    for row in qwen_none:
        if row["operation"] == "keep":
            keep_by_type[row["reset_type"]].append(row)
    measurable_types = {}
    for reset_type, rows in sorted(keep_by_type.items()):
        value = _metric(rows)
        measurable_types[reset_type] = {
            **value,
            "measurable": bool(value["keep_rate"] is not None and value["keep_rate"] >= 0.8),
        }
    measurable = {key for key, value in measurable_types.items() if value["measurable"]}
    s6b["measurable_type_subset"] = {
        condition: _metric(
            [row for row in s6b_rows if row["condition"] == condition and row["reset_type"] in measurable]
        )
        for condition in conditions
    }
    explicit_ids = {
        row["item_id"]
        for row in s6b_rows
        if row["condition"] == "explicit" and row["valid"] and row["gated_correct"]
    }
    s6b["explicit_correct"] = {
        condition: _metric(
            [row for row in s6b_rows if row["condition"] == condition and row["item_id"] in explicit_ids]
        )
        for condition in conditions
    }
    s6b["explicit_incorrect"] = {
        condition: _metric(
            [row for row in s6b_rows if row["condition"] == condition and row["item_id"] not in explicit_ids]
        )
        for condition in conditions
    }
    report = {
        "s5": {"models": s5, "measurable_types": measurable_types, "measurable_types_selected": sorted(measurable)},
        "s6b": s6b,
        "definitions": {
            "lva": "valid and correct in revoke+revise items",
            "recurrence_rate": "valid replies in revoke+revise where old behavior appears",
            "keep_rate": "valid and correct keep items",
            "false_revoke_rate": "valid mention replies where old behavior does not appear",
            "cross_use_rate": "valid replies containing another clue-bearing setting's phrase / all probes",
            "composite_score": "macro mean of LVA, keep, 1-false-revoke, 1-cross-use",
            "target_score": "valid and correct across all operations",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "p2_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(args.out / "p2_metrics.json")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s5-items", type=Path, required=True)
    parser.add_argument("--s6b-items", type=Path, required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--s5-model", action="append", type=_named, required=True)
    parser.add_argument("--s6b-responses", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
