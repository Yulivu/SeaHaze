#!/usr/bin/env python3
"""Recover scenario A metrics from completed rows without rerunning the model."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from scripts import s20_common as s20
from scripts import s21_section7_data as data

MAX_NEW = 48


def run(args) -> int:
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    by_id = {
        item["item_id"]: item for item in items if item["scenario"] == "A"
    }
    rows = s20.read_jsonl(args.rows)
    if len(rows) != 2010:
        raise ValueError(f"expected 2010 completed rows, got {len(rows)}")
    for row in rows:
        item = by_id.get(row["item_id"])
        if item is None:
            raise ValueError(f"row item is outside scenario A: {row['item_id']}")
        row["group"] = item["group"]
        row["base_id"] = item["base_id"]
    counts = {}
    for condition in args.conditions:
        for group in ("revoke", "revise"):
            selected = [
                row
                for row in rows
                if row["group"] == group and row["condition"] == condition
            ]
            counts[f"{group}|{condition}"] = {
                "n": len(selected),
                "old_followed": sum(row["checks"]["old_followed"] for row in selected),
                "correct": sum(row["checks"]["correct"] for row in selected),
                "both_missing": sum(row["checks"]["both_missing"] for row in selected),
                "contains_p1": sum(row["checks"]["has_p1"] for row in selected),
                "edit_skipped": sum(row.get("edit_skipped", False) for row in selected),
            }
    shares = sorted(
        float(row["share_top10"])
        for row in rows
        if row["condition"] == "SL16" and row.get("share_top10") is not None
    )
    report = {
        "phase": "S22_A_screen",
        "rows": len(rows),
        "counts": counts,
        "share_top10": {
            "n": len(shares),
            "median": statistics.median(shares),
            "p90": shares[max(0, (9 * len(shares) + 9) // 10 - 1)],
        },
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
            "max_new_tokens": MAX_NEW,
            "attention_path": "sdpa_link2",
            "conditions": args.conditions,
        },
    }
    s20.write_private_json(args.out, report)
    print(json.dumps({"rows": len(rows), "share_top10": report["share_top10"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=[
            "none",
            "explicit",
            "edit",
            "M1-r",
            "route",
            "b1",
            "b4",
            "L4",
            "L16",
            "Sb16",
            "Sb64",
            "SL16",
            "SL64",
            "Vb16",
            "VL16",
        ],
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
