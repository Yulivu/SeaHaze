#!/usr/bin/env python3
"""Count placeholder spellings in other history only, never emit text or IDs."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

from scripts.reset_legacy_p0b_audit import AUTHORIZED
from scripts.reset_legacy_placeholder_audit import rows, selected_rows, selection
from seahaze.reset.invalid_legacy_audit import _SLOT, _history


def summarize(items, *, p0b=False, expected=None):
    counts = Counter()
    for row in items:
        if p0b:
            messages, end = row["messages"], row["evaluation_index"]
            if type(end) is not int or end != len(messages) - 1:
                raise ValueError("invalid P0b history")
            history = messages[:end]
            excluded = {row.get(field) for field in ("rule_index", "update_index", "mention_index")}
        else:
            history = _history(row)
            positions = row.get("positions", {})
            excluded = {positions.get("setting_message_index"), positions.get("update_message_index")}
            for event in row.get("event_positions", []):
                excluded.update((event.get("setting_message_index"), event.get("update_message_index")))
        found = set()
        for index, message in enumerate(history):
            if index in excluded:
                continue
            for match in _SLOT.finditer(message["content"]):
                value = match.group()
                if re.fullmatch(r"\{\{\s*user\s*\}\}", value, re.IGNORECASE):
                    found.add("user")
                elif re.fullmatch(r"\{\{\s*char\s*\}\}", value, re.IGNORECASE):
                    found.add("char")
                else:
                    found.add("other")
        counts["items"] += 1
        counts["any_other_history"] += bool(found)
        counts.update(found)
    if expected is not None and counts["items"] != expected:
        raise ValueError("unexpected item count")
    return {key: counts[key] for key in ("items", "any_other_history", "user", "char", "other")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path)
    parser.add_argument("--select-ids-from", type=Path)
    parser.add_argument("--source-id-field", choices=("item_id", "v1_item_id"), default="item_id")
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--p0b", choices=tuple(AUTHORIZED))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.p0b:
        if args.items or args.select_ids_from or not args.runs_root:
            raise ValueError("invalid authorized P0b input")
        relative, expected = AUTHORIZED[args.p0b]
        path = args.runs_root.resolve() / relative
        if path.resolve() != path:
            raise ValueError("P0b path traverses a symlink")
        result = summarize(rows(path), p0b=True, expected=expected)
    else:
        if not args.items or args.runs_root or any(
            "seal" in part.lower() or "reserv" in part.lower() for path in (args.items, args.select_ids_from)
            if path for part in path.resolve().parts
        ):
            raise ValueError("invalid nonsealed audit input")
        selected = selection(args.select_ids_from) if args.select_ids_from else None
        items = selected_rows(args.items, selected, id_field=args.source_id_field) if selected else rows(args.items)
        result = summarize(items)
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
