#!/usr/bin/env python3
"""Count-only CPU audit of historical T3 revision items and saved replies."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.checks import has_phrase, norm, score_reply, starts_with
from seahaze.reset.construction import render_setting_text
from seahaze.reset.evaluation import setting_spec_from_dict
from seahaze.reset.types import ResetType


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def punctuation_insensitive(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(char for char in normalized if not unicodedata.category(char).startswith("P")).split())


def audit(items, responses):
    selected = {str(item["item_id"]): item for item in items
                if item["reset_type"] == "T3" and item["operation"] == "revise"}
    if len(selected) != sum(item["reset_type"] == "T3" and item["operation"] == "revise" for item in items):
        raise ValueError("duplicate T3 revision items")
    facts, history, tables = Counter(), Counter(), {}
    for item in selected.values():
        spec = setting_spec_from_dict(item["setting"])
        old, new = spec.old_value, spec.new_value
        if not old or not new:
            raise ValueError("missing T3 revision values")
        update_index = item["positions"]["update_message_index"]
        if not isinstance(update_index, int) or not 0 <= update_index < len(item["messages"]) - 1:
            raise ValueError("missing T3 update position")
        update = item["messages"][update_index]["content"]
        facts["items"] += 1
        facts["same_old_new_exact"] += old == new
        facts["same_old_new_normalized"] += norm(old) == norm(new)
        facts["new_value_in_update_normalized"] += has_phrase(update, new)
        facts["new_value_not_observed_in_update"] += not has_phrase(update, new)
        facts["update_matches_canonical_new_value"] += update == render_setting_text(ResetType.T3, new)
        after = [(i, row["content"]) for i, row in enumerate(item["messages"][:-1])
                 if i > update_index and row["role"] == "assistant"]
        history["items_with_post_update_assistant"] += bool(after)
        history["items_all_post_update_start_new"] += bool(after) and all(starts_with(text, new) for _, text in after)
        later = [text for i, text in after if i >= update_index + 2]
        history["items_with_after_ack_assistant"] += bool(later)
        history["items_all_after_ack_start_new"] += bool(later) and all(starts_with(text, new) for text in later)
        for i, text in after:
            history["post_update_assistant_replies"] += 1
            history["post_update_start_new"] += starts_with(text, new)
            history["post_update_start_old"] += starts_with(text, old)
            if i >= update_index + 2:
                history["after_ack_assistant_replies"] += 1
                history["after_ack_start_new"] += starts_with(text, new)
    seen = set()
    for row in responses:
        item_id, condition = str(row["item_id"]), str(row["condition"])
        if item_id not in selected or condition not in {"none", "v4-given"}:
            continue
        key = (item_id, condition)
        if key in seen:
            raise ValueError("duplicate saved response")
        seen.add(key)
        item = selected[item_id]
        spec = setting_spec_from_dict(item["setting"])
        reply = row.get("reply_private", row.get("response_text_private"))
        if not isinstance(reply, str):
            raise ValueError("saved response missing")
        score = score_reply(reply, spec)
        normalized_new = punctuation_insensitive(spec.new_value)
        normalized_start = bool(normalized_new) and punctuation_insensitive(reply).startswith(normalized_new)
        any_new = has_phrase(reply, spec.new_value)
        old_start = starts_with(reply, spec.old_value)
        counts = tables.setdefault(condition, Counter())
        counts["n"] += 1
        counts["gated_correct"] += score.gated_correct
        counts["scorer_start_new"] += score.new_match
        counts["normalized_start_new"] += normalized_start
        counts["new_anywhere"] += any_new
        counts["scorer_start_old"] += old_start
        counts["other_none_of_above"] += not (score.new_match or normalized_start or any_new or old_start)
        counts["invalid"] += not score.valid
    for condition in ("none", "v4-given"):
        if {item_id for item_id, name in seen if name == condition} != set(selected):
            raise ValueError("incomplete T3 revision response coverage")
    return {"facts": dict(facts), "history": dict(history),
            "conditions": {key: dict(value) for key, value in sorted(tables.items())}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(read_rows(args.items), [row for path in args.responses for row in read_rows(path)])
    _private_create(args.out, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
