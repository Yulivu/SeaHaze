#!/usr/bin/env python3
"""Repair one synthetic T-hard phrase collision without overwriting inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.checks import norm
from seahaze.reset.p9_data import (
    history_from_dict,
    phrase_occurrence_counts,
    read_jsonl,
)
from seahaze.reset.phrases import _entries
from seahaze.reset.types import ResetType


def _replace(value, old: str, new: str) -> tuple[object, int]:
    if isinstance(value, str):
        count = value.count(old)
        return value.replace(old, new), count
    if isinstance(value, list):
        output = []
        total = 0
        for item in value:
            replaced, count = _replace(item, old, new)
            output.append(replaced)
            total += count
        return output, total
    if isinstance(value, dict):
        output = {}
        total = 0
        for key, item in value.items():
            replaced, count = _replace(item, old, new)
            output[key] = replaced
            total += count
        return output, total
    return value, 0


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> int:
    if args.old == args.new:
        raise ValueError("old and new phrases must differ")
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    all_table_strings = json.dumps(table, ensure_ascii=False)
    if args.old not in all_table_strings:
        raise ValueError("old phrase is absent from the table")
    if args.new in all_table_strings:
        raise ValueError("new phrase already appears in the table")
    train_histories = [
        history_from_dict(row)
        for row in read_jsonl(args.train_histories)
    ]
    training_text = "\n".join(
        norm(str(message.get("content", "")))
        for history in train_histories
        for message in history.messages
    )
    if norm(args.new) in training_text:
        raise ValueError("new phrase occurs in training text")

    replacement_table, table_count = _replace(table, args.old, args.new)
    output_items = {}
    item_counts = {}
    for path in args.items:
        rows = read_jsonl(path)
        replaced_rows, count = _replace(rows, args.old, args.new)
        output_items[path.name] = replaced_rows
        item_counts[path.name] = count

    phrases = [
        phrase
        for reset_type in (
            ResetType.T1,
            ResetType.T2,
            ResetType.T3,
            ResetType.T7,
            ResetType.T8,
        )
        for phrase in _entries(replacement_table, reset_type)
    ]
    occurrences = phrase_occurrence_counts(train_histories, phrases)
    nonzero = {phrase: count for phrase, count in occurrences.items() if count}
    if nonzero:
        raise RuntimeError(f"replacement table still has {len(nonzero)} colliding phrases")

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_json(args.out / args.phrase_table.name, replacement_table)
    for name, rows in output_items.items():
        _write_jsonl(args.out / name, rows)
    report = {
        "old_phrase": args.old,
        "new_phrase": args.new,
        "table_replacements": table_count,
        "item_replacements": item_counts,
        "phrases_checked": len(phrases),
        "training_occurrences": sum(occurrences.values()),
        "nonzero_phrases": len(nonzero),
        "checks": {
            "new_phrase_absent_from_training": True,
            "all_new_phrases_absent_from_training": not nonzero,
        },
    }
    _write_json(args.out / "phrase_collision_repair_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--items", type=Path, action="append", required=True)
    parser.add_argument("--train-histories", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
