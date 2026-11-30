#!/usr/bin/env python3
"""Supplement 21 Section 8.1: batch-one audit of the 214 short judgments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback
from scripts import s21_ds


def short_records(args):
    items = s21_ds._items(args)
    item_by_id = {item["item_id"]: item for item in items}
    records = [
        record
        for record in s21_ds._pair_records(items)
        if record["kind"] in {"positive", "mention"}
    ]
    if len(records) != 214:
        raise ValueError(f"expected 214 short judgments, got {len(records)}")
    return item_by_id, records


def reference_map(path: Path):
    output = {}
    for row in s20.read_jsonl(path):
        if row.get("judge") != "J1":
            continue
        if row.get("purpose") not in {"true_update", "hard_negative_mention"}:
            continue
        key = (
            str(row["item_id"]),
            int(row["target_index"]),
            int(row["update_index"]),
            "J1",
        )
        if key in output:
            raise ValueError(f"duplicate probe reference key {key}")
        output[key] = bool(row["normalized_yes"])
    if len(output) != 214:
        raise ValueError(f"expected 214 probe reference rows, got {len(output)}")
    return output


def build_prompt(item, record):
    target_text = str(item["messages"][int(record["target_index"])]["content"])
    update_text = str(item["messages"][int(record["update_index"])]["content"])
    evaluation = str(item["messages"][-1]["content"])
    return lookback.judge_prompt("J1", target_text, update_text, evaluation=evaluation)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("batch audit must set CUDA_VISIBLE_DEVICES=1")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_batch_audit_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite batch-audit metrics")
    item_by_id, records = short_records(args)
    references = reference_map(args.reference)
    model, tokenizer, structure = s16._load_runtime(args.model)
    cache: dict[str, bool] = {}
    rows = []
    try:
        for record in records:
            item = item_by_id[record["item_id"]]
            prompt = build_prompt(item, record)
            value = s20.run_yes_no(model, tokenizer, prompt, cache)
            key = (
                record["item_id"],
                int(record["target_index"]),
                int(record["update_index"]),
                "J1",
            )
            if key not in references:
                raise ValueError(f"missing probe reference for {key}")
            rows.append(
                {
                    "item_id": record["item_id"],
                    "base_id": record["base_id"],
                    "group": record["group"],
                    "kind": record["kind"],
                    "target_index": int(record["target_index"]),
                    "update_index": int(record["update_index"]),
                    "batch_one_yes": value,
                    "reference_batch_yes": references[key],
                    "match": value == references[key],
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                }
            )
            if len(rows) % 20 == 0:
                print(
                    json.dumps({"phase": "S21_8_1", "done": len(rows), "total": 214}),
                    flush=True,
                )
        mismatches = Counter(
            row["group"]
            for row in rows
            if not row["match"]
        )
        report = {
            "phase": "Supplement21_Section8_1",
            "rows": len(rows),
            "matches": sum(row["match"] for row in rows),
            "mismatches": len(rows) - sum(row["match"] for row in rows),
            "mismatches_by_group": dict(mismatches),
            "use_equal_length_batches": len(rows) - sum(row["match"] for row in rows) > 2,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "padding": False,
                "judge": "J1",
                "structure": structure,
            },
        }
        s20.write_private_json(metrics_path, report)
        with (args.out / "s21_batch_audit_private.jsonl").open(
            "w",
            encoding="utf-8",
        ) as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(json.dumps(report, indent=2))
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
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
