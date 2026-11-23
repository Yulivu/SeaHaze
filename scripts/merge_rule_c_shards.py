#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from seahaze.stage_bc import _stage_c_summary
from seahaze.text import write_json


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _merge_rows(paths: list[Path], key: str) -> list[dict[str, str]]:
    merged: dict[str, dict[str, str]] = {}
    for path in paths:
        for row in _read_csv(path):
            previous = merged.get(row[key])
            if previous is not None and previous != row:
                raise ValueError(f"Conflicting duplicate row for {row[key]}")
            merged[row[key]] = row
    return sorted(merged.values(), key=lambda row: row[key])


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--status-csv", type=Path, action="append", required=True)
    parser.add_argument("--recall-csv", type=Path, action="append", required=True)
    parser.add_argument("--summary", type=Path, action="append", required=True)
    args = parser.parse_args()

    status_rows = _merge_rows(args.status_csv, "question_id")
    recall_rows = _merge_rows(args.recall_csv, "question_id")
    _write_rows(args.output_dir / "stage_c_status.csv", status_rows)
    _write_rows(args.output_dir / "stage_c_recall.csv", recall_rows)
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in args.summary]
    metadata = dict(summaries[0]["metadata"])
    metadata["data_commits"] = sorted({row["run_commit"] for row in status_rows})
    summary = _stage_c_summary(status_rows, recall_rows, args.output_dir, metadata)
    write_json(args.output_dir / "stage_c_summary.json", summary)
    write_json(
        args.output_dir / "shard_merge.json",
        {
            "status_rows": len(status_rows),
            "recall_rows": len(recall_rows),
            "commits": Counter(row["run_commit"] for row in status_rows),
            "inputs": [str(path) for path in (*args.status_csv, *args.recall_csv, *args.summary)],
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
