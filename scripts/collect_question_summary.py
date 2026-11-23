#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows: dict[tuple[str, str, str], dict[str, object]] = defaultdict(dict)

    for row in read_csv(args.run_dir / "stage_a_scores.csv"):
        key = (row["source"], row["question_id"], row["variant"])
        rows[key].update(
            {
                "source": row["source"],
                "question_id": row["question_id"],
                "setting": row["variant"],
                "current_sum": row["current_sum"],
                "stale_sum": row["stale_sum"],
                "margin": row["margin"],
                "stale_biased": row["stale_biased"],
            }
        )

    for row in read_csv(args.run_dir / "stage_b_scores.csv"):
        key = (row["source"], row["question_id"], "patchkv")
        rows[key].update(
            {
                "source": row["source"],
                "question_id": row["question_id"],
                "setting": "patchkv",
                "margin": row["patch_margin"],
                "delta_patch": row["delta_patch"],
                "delta_context": row["delta_context"],
            }
        )

    for row in read_csv(args.run_dir / "stage_c_status.csv"):
        for setting in ("a", "b", "c", "d"):
            key = (row["source"], row["question_id"], setting)
            rows[key].update(
                {
                    "source": row["source"],
                    "question_id": row["question_id"],
                    "setting": setting,
                    "margin": row[f"{setting}_margin"],
                    "valid_question": 1,
                }
            )

    recall: dict[tuple[str, str], dict[str, str]] = {}
    for row in read_csv(args.run_dir / "stage_c_recall.csv"):
        recall[(row["source"], row["question_id"])] = row
    for key, values in rows.items():
        source, question_id, setting = key
        recall_row = recall.get((source, question_id))
        if recall_row and setting in {"b", "d"}:
            values["recall_method_minus_window_sum"] = recall_row.get("patch_minus_window_sum", "")
            values["recall_full_minus_window_sum"] = recall_row.get("full_minus_window_sum", "")

    for row in read_csv(args.run_dir / "stage_d_status.csv"):
        key = (row["source"], row["question_id"], row["method"])
        rows[key].update(
            {
                "source": row["source"],
                "question_id": row["question_id"],
                "setting": row["method"],
                "margin": row["margin"],
                "stale_biased": row["stale_biased"],
                "session_count": row["sessions"],
                "write_seconds_mean": row["write_seconds_mean"],
                "patch_bytes": row["patch_bytes"],
                "statistics_bytes": row["memory_bytes"],
                "ritual_type": row.get("ritual_type", ""),
                "arrangement": row.get("arrangement", ""),
                "generation_result": row.get("generation_result", ""),
            }
        )

    for row in read_csv(args.run_dir / "stage_d_recall.csv"):
        key = (row["source"], row["question_id"], row["method"])
        rows[key].update(
            {
                "source": row["source"],
                "question_id": row["question_id"],
                "setting": row["method"],
                "recall_method_minus_window_sum": row["method_minus_window_sum"],
                "recall_full_minus_window_sum": row["full_minus_window_sum"],
            }
        )

    output = args.output or args.run_dir / "question_summary.csv"
    fieldnames = [
        "source",
        "question_id",
        "setting",
        "valid_question",
        "current_sum",
        "stale_sum",
        "margin",
        "stale_biased",
        "recall_method_minus_window_sum",
        "recall_full_minus_window_sum",
        "general_kl_sum",
        "evaluation_tokens",
        "session_count",
        "write_seconds_mean",
        "patch_bytes",
        "statistics_bytes",
        "ritual_type",
        "arrangement",
        "generation_result",
        "delta_patch",
        "delta_context",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda row: (row["source"], row["question_id"], row["setting"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
