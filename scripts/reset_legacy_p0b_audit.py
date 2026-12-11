#!/usr/bin/env python3
"""Count placeholders in the two expressly authorized P0b item files only."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.invalid_legacy_audit import contains_slot

AUTHORIZED = {
    "dev2": ("s29/newdata-sealed-v1/s29_items-v1.jsonl", 450),
    "sealed_1204": ("s31/newdata-sealed-v1/s31_items-v1.jsonl", 446),
}


def summarize(rows, expected):
    counts = Counter()
    ids = set()
    for row in rows:
        item_id = row.get("item_id")
        messages = row.get("messages")
        end = row.get("evaluation_index")
        if (not isinstance(item_id, str) or not item_id or item_id in ids
                or not isinstance(messages, list) or type(end) is not int or end != len(messages) - 1):
            raise ValueError("invalid item identity or evaluation position")
        ids.add(item_id)
        locations = {}
        for field, category in (("rule_index", "setting"), ("update_index", "update"),
                                ("mention_index", "mention")):
            index = row.get(field)
            if index is None and field != "rule_index":
                continue
            if type(index) is not int or not 0 <= index < end or index in locations:
                raise ValueError("invalid or overlapping event position")
            locations[index] = category
        found = set()
        for index, message in enumerate(messages[:end]):
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError("invalid message")
            if index in locations and message.get("role") != "user":
                raise ValueError("event position is not a user message")
            if contains_slot(message["content"]):
                found.add(locations.get(index, "other_history"))
        counts["items"] += 1
        counts["any_history"] += bool(found)
        counts.update(found)
    if counts["items"] != expected:
        raise ValueError("unexpected item count")
    return {key: counts[key] for key in ("items", "any_history", "setting", "update", "mention", "other_history")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(AUTHORIZED), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    relative, expected = AUTHORIZED[args.dataset]
    path = args.runs_root.resolve() / relative
    if path.resolve() != path:
        raise ValueError("authorized input must not traverse a symlink")

    def rows():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    result = summarize(rows(), expected)
    descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
