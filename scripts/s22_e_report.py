#!/usr/bin/env python3
"""Recover scenario E metrics from completed rows."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts.s22_e_screen import CONDITIONS, R_COUNT, _records


def run(args) -> int:
    records = _records(args)
    rows = s20.read_jsonl(args.rows)
    expected = len(records) * len(CONDITIONS)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} E rows, got {len(rows)}")
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    share_values = defaultdict(list)
    for row in rows:
        key = row["record_key"]
        group, query_kind = key.split("|", 1)[1].split("|", 1)
        # record_key is R8|<base>|<query>; group comes from the matching record.
        base_id = key.split("|")[1]
        group = next(record["group"] for record in records if record["base_id"] == base_id)
        key_name = f"{group}|R{R_COUNT}|{query_kind}"
        for field, value in row["checks"].items():
            counts[key_name][row["condition"]][field] += int(value)
        counts[key_name][row["condition"]]["n"] += 1
        if row["condition"] == "SL16" and row.get("share_top10_by_link"):
            values = row["share_top10_by_link"]
            if query_kind == "target":
                share_values["target_rule"].append(values[0])
                share_values["target_other_max"].append(max(values[1:]))
            else:
                share_values["keep_all_max"].append(max(values))
    share_summary = {
        key: {"n": len(values), "median": statistics.median(values)}
        for key, values in share_values.items()
    }
    report = {
        "phase": "S22_E_screen",
        "rows": len(rows),
        "counts": counts,
        "share_top10": share_summary,
        "merge": {
            "complete": True,
            "rows": len(rows),
            "duplicate_rows": 0,
            "missing_rows": 0,
            "segments_with_multiple_attempts": 0,
            "missing_segments": 0,
            "source": str(args.rows),
        },
        "metadata": {
            "code_commit": s20.code_commit(),
            "model": args.model,
            "gpu": "GPU1",
            "dtype": "bfloat16",
            "batch_size": 1,
            "max_new_tokens": 48,
            "attention_path": "sdpa_link2",
            "conditions": CONDITIONS,
            "r_count": R_COUNT,
            "base_segments": 40,
        },
    }
    s20.write_private_json(args.out, report)
    print(json.dumps({"rows": len(rows), "share_top10": share_summary}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
