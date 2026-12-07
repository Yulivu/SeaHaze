#!/usr/bin/env python3
"""Measure the Q8 first-token latency proxy on 20 ReSet items."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s22_f_run, s26_auto38, s31_version


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sample(items, detections, count):
    by_operation = defaultdict(list)
    for item in items:
        if detections.get(item["item_id"]):
            by_operation[item["operation"]].append(item)
    selected = []
    operations = sorted(by_operation)
    cursor = 0
    while len(selected) < count:
        added = False
        for operation in operations:
            if cursor < len(by_operation[operation]) and len(selected) < count:
                selected.append(by_operation[operation][cursor])
                added = True
        if not added:
            break
        cursor += 1
    return selected


def _first_token(model, tokenizer, prepared, cache, links=None, user_mask=None):
    if links:
        s16.CTX.update(
            sub_links=links,
            sub_g=16.0,
            sub_user_mask=user_mask,
        )
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=cache,
                use_cache=True,
            )
        return int(output.logits[0, -1].argmax().item())
    finally:
        s16._reset_ctx()


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Q8 latency requires CUDA_VISIBLE_DEVICES=1")
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    items = _sample(_read_jsonl(args.items), detections, args.count)
    ledger = {
        row["item_id"]: row["messages"]
        for row in _read_jsonl(args.ledger_rows)
        if row.get("condition") == "ledger" and row.get("messages")
    }
    items = [item for item in items if item["item_id"] in ledger]
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    observations = []
    try:
        warm = s17._prepare_messages(
            tokenizer,
            items[0]["messages"],
            target_index=None,
            preserve_thinking=False,
        )
        warm_cache = s22_f_run.s21_core.read_prefix(model, warm["prefix_ids"])
        _first_token(model, tokenizer, warm, warm_cache)
        del warm_cache, warm
        for round_index in range(args.rounds):
            for item_index, item in enumerate(items):
                entries = detections[item["item_id"]]
                base_messages = item["messages"]
                conditions = ["none", "v4-auto", "ledger"]
                shift = (round_index + item_index) % len(conditions)
                conditions = conditions[shift:] + conditions[:shift]
                for condition in conditions:
                    condition_started = time.perf_counter()
                    messages = base_messages if condition != "ledger" else ledger[item["item_id"]]
                    prepared = s17._prepare_messages(
                        tokenizer,
                        messages,
                        target_index=None,
                        preserve_thinking=False,
                    )
                    cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                    links = None
                    mask = None
                    if condition == "v4-auto":
                        rules = s26_auto38._rules(prepared, entries)
                        links = [
                            s31_version.make_link(rule, math.exp(4))
                            for rule in rules
                        ]
                        mask = s31_version.user_mask_for_prepared(prepared, device="cuda:0")
                    _first_token(model, tokenizer, prepared, cache, links, mask)
                    elapsed = time.perf_counter() - condition_started
                    observations.append(
                        {
                            "item_id": item["item_id"],
                            "base_id": item["base_id"],
                            "operation": item["operation"],
                            "condition": condition,
                            "round": round_index,
                            "first_token_seconds": elapsed,
                        }
                    )
                    del cache, prepared
            print(
                json.dumps(
                    {
                        "phase": "reset_q8_latency",
                        "round": round_index + 1,
                        "rounds": args.rounds,
                    }
                ),
                flush=True,
            )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    by_item_condition = defaultdict(list)
    for row in observations:
        by_item_condition[(row["item_id"], row["condition"])].append(row["first_token_seconds"])
    item_ids = sorted({row["item_id"] for row in observations})
    ratios = {}
    for condition in ("v4-auto", "ledger"):
        values = []
        for item_id in item_ids:
            none_value = statistics.median(by_item_condition[(item_id, "none")])
            condition_value = statistics.median(by_item_condition[(item_id, condition)])
            values.append(condition_value / none_value)
        ratios[condition] = {
            "median_ratio": statistics.median(values),
            "mean_ratio": statistics.fmean(values),
            "items": len(values),
        }
    report = {
        "items": len(items),
        "rounds": args.rounds,
        "conditions": ["none", "v4-auto", "ledger"],
        "index_condition": "NOT_RUN_INDEX_UNRELIABLE",
        "median_first_token_seconds": {
            condition: statistics.median(
                row["first_token_seconds"]
                for row in observations
                if row["condition"] == condition
            )
            for condition in ("none", "v4-auto", "ledger")
        },
        "paired_ratio": ratios,
        "observations": len(observations),
        "structure": structure,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--ledger-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
