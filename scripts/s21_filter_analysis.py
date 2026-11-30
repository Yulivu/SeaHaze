#!/usr/bin/env python3
"""Addendum Section 6.1/6.2 detection audit and empty-message filter."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback
from scripts import s20_lookback_run as old


def _items(args):
    return old._load_items(args)[0]


def _s10_rows(path: Path):
    return {
        (row["item_id"], row["condition"]): row
        for row in s20.read_jsonl(path)
    }


def _empty_prompt(item, target_index):
    target = str(item["messages"][int(target_index)]["content"])
    evaluation = str(item["messages"][-1]["content"])
    return lookback.judge_prompt("J1", target, "Okay.", evaluation=evaluation)


def _table_61(items, detections, s10_rows):
    rows = []
    for item in items:
        if item["group"] != "revise":
            continue
        key = (item["item_id"], "R-M1-r-auto")
        row = s10_rows.get(key)
        if row is None:
            raise ValueError(f"missing Section 10 row for {item['item_id']}")
        found = detections[item["item_id"]]["detections_private"]
        true_update = int(item["annotated_update_index"])
        true_detection = any(
            int(entry["target_index"]) == int(item["rule_index"])
            and int(entry["update_index"]) == true_update
            for entry in found
        )
        bad_old = any(int(entry["target_index"]) == true_update for entry in found)
        checks = row["checks"]
        rows.append(
            {
                "item_id": item["item_id"],
                "detected": bool(found),
                "true_update": true_detection,
                "other_detection_targets_update": bad_old,
                "correct": bool(checks.get("wide_correct")),
                "contains_p1": bool(checks.get("old_rule_followed")),
                "both_missing": bool(checks.get("both_missing")),
            }
        )
    buckets = {
        "not_detected": [row for row in rows if not row["detected"]],
        "detected_clean": [
            row for row in rows if row["detected"] and not row["other_detection_targets_update"]
        ],
        "detected_targets_update": [
            row for row in rows if row["detected"] and row["other_detection_targets_update"]
        ],
    }
    return {
        key: {
            "n": len(values),
            "correct": sum(row["correct"] for row in values),
            "contains_p1": sum(row["contains_p1"] for row in values),
            "both_missing": sum(row["both_missing"] for row in values),
        }
        for key, values in buckets.items()
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("filter analysis must set CUDA_VISIBLE_DEVICES=1")
    items = _items(args)
    detections = s20.read_by_id(args.detections, key="item_id")
    s10_rows = _s10_rows(args.section10_rows)
    table = _table_61(items, detections, s10_rows)
    model, tokenizer, structure = s16._load_runtime(args.model)
    decisions = {}
    calls = 0
    try:
        for item in items:
            for entry in detections[item["item_id"]]["detections_private"]:
                target = int(entry["target_index"])
                key = (item["item_id"], target)
                if key in decisions:
                    continue
                prompt = _empty_prompt(item, target)
                decisions[key] = s20.run_yes_no(model, tokenizer, prompt)
                calls += 1
        filtered = {}
        for item in items:
            kept = []
            for entry in detections[item["item_id"]]["detections_private"]:
                if not decisions[(item["item_id"], int(entry["target_index"]))]:
                    kept.append(entry)
            filtered[item["item_id"]] = kept
        before = Counter()
        after = Counter()
        for item in items:
            group = item["group"]
            original = detections[item["item_id"]]["detections_private"]
            before[group] += len(original)
            after[group] += len(filtered[item["item_id"]])
            before[f"{group}_rule"] += sum(
                int(entry["target_index"]) == int(item["rule_index"]) for entry in original
            )
            after[f"{group}_rule"] += sum(
                int(entry["target_index"]) == int(item["rule_index"])
                for entry in filtered[item["item_id"]]
            )
        filter_table = {}
        for group in ("keep", "hardneg", "revoke", "revise"):
            selected = [item for item in items if item["group"] == group]
            filter_table[group] = {
                "before": {
                    "detections": before[group],
                    "rule_detections": before[f"{group}_rule"],
                },
                "after": {
                    "detections": after[group],
                    "rule_detections": after[f"{group}_rule"],
                },
                "segments": len(selected),
            }
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(args.out, 0o700)
        private_path = args.out / "filtered_detections_private.jsonl"
        with private_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for item in items:
                handle.write(
                    json.dumps(
                        {
                            "item_id": item["item_id"],
                            "group": item["group"],
                            "base_id": item["base_id"],
                            "detections_private": filtered[item["item_id"]],
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        report = {
            "phase": "S21_addendum_filter_analysis",
            "table_6_1_revise": table,
            "empty_message_judgments": calls,
            "filter": filter_table,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "structure": structure,
            },
        }
        s20.write_private_json(args.out / "filter_analysis_metrics.json", report)
        print(json.dumps({"rows": len(items), "empty_judgments": calls, "filter": filter_table}, indent=2))
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--section10-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
