#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from seahaze.provenance import write_stage_note
from seahaze.stage_bc import _rules_b3_summary
from seahaze.text import write_json


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _row_key(row: dict[str, str]) -> tuple[str, str]:
    return row["question_id"], row["reference_set"]


def _sort_key(row: dict[str, str]) -> tuple[int, int, int]:
    base_index = int(row["base_question_id"].rsplit("-", 1)[1])
    reference_order = {"demonstration": 0, "default": 1}[row["reference_set"]]
    variant = row["trigger_variant"]
    variant_order = 0 if variant == "original" else int(variant.rsplit("-", 1)[1])
    return base_index, reference_order, variant_order


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, action="append", required=True)
    parser.add_argument("--summary", type=Path, action="append", required=True)
    args = parser.parse_args()

    merged: dict[tuple[str, str], dict[str, str]] = {}
    for path in args.csv:
        for row in _read_csv(path):
            key = _row_key(row)
            previous = merged.get(key)
            if previous is not None and previous != row:
                raise ValueError(f"Conflicting duplicate row for {key}")
            merged[key] = row
    rows = sorted(merged.values(), key=_sort_key)

    demonstration_rows = [row for row in rows if row["reference_set"] == "demonstration"]
    default_rows = [row for row in rows if row["reference_set"] == "default"]
    if len(demonstration_rows) != 220:
        raise ValueError(f"Expected 220 demonstration rows, got {len(demonstration_rows)}")
    if len(default_rows) != 68:
        raise ValueError(f"Expected 68 default rows, got {len(default_rows)}")

    output_csv = args.output_dir / "stage_b_rules_b3.csv"
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    shard_summaries = [json.loads(path.read_text(encoding="utf-8")) for path in args.summary]
    metadata = dict(shard_summaries[0]["metadata"])
    metadata["data_commits"] = sorted({row["run_commit"] for row in rows})
    demonstration_stats: dict[str, dict[str, object]] = {}
    for summary in shard_summaries:
        rules = summary.get("sources", {}).get("ritual_rules", {})
        for item in rules.get("demonstration_stats", []):
            demonstration_stats[str(item["question_id"])] = item
    rules_summary = _rules_b3_summary(
        rows,
        args.output_dir,
        list(demonstration_stats.values()),
    )
    summary = {
        "metadata": metadata,
        "sources": {"ritual_rules": rules_summary},
    }
    write_json(args.output_dir / "stage_b_summary.json", summary)
    write_stage_note(args.output_dir, "b", summary, metadata)
    write_json(
        args.output_dir / "shard_merge.json",
        {
            "input_csvs": [str(path) for path in args.csv],
            "input_summaries": [str(path) for path in args.summary],
            "rows": len(rows),
            "segments": {
                "demonstration": len({row["base_question_id"] for row in demonstration_rows}),
                "default": len({row["base_question_id"] for row in default_rows}),
            },
            "data_commits": Counter(row["run_commit"] for row in rows),
        },
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "demonstration_segments": 55,
                "default_segments": 17,
                "decision": rules_summary["decision"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
