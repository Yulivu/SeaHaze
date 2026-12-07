#!/usr/bin/env python3
"""Score frozen-method ReSet output rows with aggregate-only reports."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from seahaze.reset.evaluation import score_responses
from seahaze.reset.metrics import invalid_reason_counts, summarize_rows


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args) -> int:
    items = _read_jsonl(args.items)
    source_rows = _read_jsonl(args.responses)
    responses = [
        {
            **row,
            "response_text_private": row.get("reply_private", row.get("response_text_private", "")),
        }
        for row in source_rows
    ]
    rows = score_responses(items, responses)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "scored_rows_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[str(row["condition"])].append(row)
    report = {}
    for condition, selected in sorted(by_condition.items()):
        report[condition] = {
            "overall": summarize_rows(selected, "condition"),
            "by_operation": summarize_rows(selected, "operation"),
            "by_type": summarize_rows(selected, "reset_type"),
            "by_ambiguity": summarize_rows(selected, "ambiguity"),
            "invalid_reasons": invalid_reason_counts(selected),
        }
    (args.out / "score_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({condition: len(rows) for condition, rows in by_condition.items()}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
