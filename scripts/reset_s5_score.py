#!/usr/bin/env python3
"""Score ReSet behavior rows and emit aggregate tables only."""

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
    responses = _read_jsonl(args.responses)
    rows = score_responses(items, responses)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "scored_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row)
    report = {}
    for condition, selected in sorted(by_condition.items()):
        report[condition] = {
            "overall": summarize_rows(selected, "reset_type"),
            "by_operation": summarize_rows(selected, "operation"),
            "by_ambiguity": summarize_rows(selected, "ambiguity"),
            "invalid_reasons": invalid_reason_counts(selected),
        }
    (args.out / "score_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"conditions": {key: len(value) for key, value in by_condition.items()}}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
