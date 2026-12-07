#!/usr/bin/env python3
"""Attach cross-family judge decisions to ReSet items."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.judges import majority_label, vote_decision
from seahaze.reset.types import Operation


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _parse_judge(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("judge must be NAME=ROW_DIR")
    return name, Path(path)


def run(args) -> int:
    items = _read_jsonl(args.items)
    judges = {
        name: {
            str(row["item_id"]): str(row["label"])
            for row in _read_jsonl(row_dir / "judge_rows_private.jsonl")
        }
        for name, row_dir in args.judge
    }
    item_ids = set.intersection(*(set(rows) for rows in judges.values()))
    annotated = []
    accepted = []
    by_operation = Counter()
    for item in items:
        copied = dict(item)
        item_id = str(item["item_id"])
        if item_id in item_ids:
            labels = [judges[name][item_id] for name in sorted(judges)]
            decision = vote_decision(
                Operation(str(item["operation"])),
                [label == "yes" for label in labels],
            )
            decision["majority"] = majority_label(labels)
            copied["judge"] = decision
            copied["judge_accepted"] = bool(decision["accepted"])
            by_operation[item["operation"]] += 1
        else:
            copied["judge"] = {"accepted": True, "disputed": False, "votes": 0}
            copied["judge_accepted"] = True
        annotated.append(copied)
        if copied["judge_accepted"]:
            accepted.append(copied)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(args.out / "reset_items_judged_private.jsonl", annotated)
    _write_jsonl(args.out / "reset_items_judge_accepted_private.jsonl", accepted)
    summary = {
        "input_items": len(items),
        "judged_items": len(item_ids),
        "accepted_items": len(accepted),
        "excluded_items": len(items) - len(accepted),
        "judged_by_operation": dict(sorted(by_operation.items())),
    }
    (args.out / "s4_judge_apply_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--judge", action="append", type=_parse_judge, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
