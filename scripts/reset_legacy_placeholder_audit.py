#!/usr/bin/env python3
"""Count INVALID non-sealed legacy inputs; emit aggregate counts only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.invalid_legacy_audit import summarize


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def selection(path):
    ids = []
    for row in rows(path):
        item_id = row.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("selection missing item ID")
        ids.append(item_id)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("empty or duplicate selection")
    return set(ids)


def selected_rows(path, selected, *, id_field="item_id"):
    found = set()
    for row in rows(path):
        item_id = row.get(id_field)
        if item_id not in selected:
            continue
        if item_id in found:
            raise ValueError("duplicate selected item in source")
        found.add(item_id)
        yield row
    if found != selected:
        raise ValueError("selected items missing from source")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--select-ids-from", type=Path)
    parser.add_argument("--source-id-field", choices=("item_id", "v1_item_id"), default="item_id")
    args = parser.parse_args()
    for path in (args.items, args.select_ids_from):
        if path and any("seal" in part.lower() or "reserv" in part.lower() for part in path.resolve().parts):
            raise ValueError("legacy sealed input is not authorized")
    if args.select_ids_from:
        selected = selection(args.select_ids_from)
        result = summarize(lambda: selected_rows(args.items, selected, id_field=args.source_id_field))
    else:
        if args.source_id_field != "item_id":
            raise ValueError("source ID field requires a selection")
        result = summarize(lambda: rows(args.items))
    descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
