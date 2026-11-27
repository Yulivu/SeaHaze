#!/usr/bin/env python3
"""Supplement 20 D2-only AUC for true updates versus hard-negative mentions."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20


def _auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    wins = 0.0
    for pos in positive:
        for neg in negative:
            wins += 1.0 if pos > neg else 0.5 if pos == neg else 0.0
    return wins / (len(positive) * len(negative))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--hard-negatives", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("S20 D2 AUC requires the approved GPU1 UUID")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    raw_path = args.out / "s20_d2_auc_private_raw.jsonl"
    metrics_path = args.out / "s20_d2_auc_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed D2 AUC metrics")

    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.hard_negatives)
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, _ = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    jobs = []
    for item in items:
        if item["group"] in {"revoke", "revise"}:
            target_index = int(targets[item["base_id"]]["target_message_index"])
            jobs.append((item, int(item["update_index"]), target_index, "true"))
        elif item["group"] == "hardneg":
            jobs.append((item, int(item["mention_index"]), int(item["rule_index"]), "hardneg"))
    existing = s20.read_by_id(raw_path)
    model, tokenizer, _structure = s16._load_runtime(args.model)
    try:
        for index, (item, update_index, target_index, kind) in enumerate(jobs, start=1):
            task_id = f"{item['item_id']}|D2AUC"
            if task_id in existing:
                continue
            prepared = s20.prepare_detection_query(tokenizer, item["messages"], update_index)
            for entry in prepared["preceding_user_messages"]:
                entry["is_rule"] = entry["message_index"] == item.get("rule_index")
            capture_output, captured = s16._capture_with_prefix(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                prepared["spans"],
                query_span=prepared["update_query_span"],
            )
            token_counts = [entry["token_count"] for entry in prepared["preceding_user_messages"]]
            layers = {}
            for layer in sorted(captured):
                mass = captured[layer].float().mean(dim=1).numpy()
                import numpy as np

                layers[str(layer)] = (mass / np.sqrt(np.asarray(token_counts, dtype=np.float64))[None, :]).tolist()
            ranking = s17._rank_target(
                {
                    "base_id": item["item_id"],
                    "preceding_user_messages": prepared["preceding_user_messages"],
                    "layer_head_message_scores_div_sqrt_tokens": layers,
                },
                read_heads,
            )
            scores = {
                int(message_index): float(score)
                for message_index, score in zip(
                    ranking["ranked_message_indices"], ranking["ranked_scores"], strict=True
                )
            }
            row = {
                "task_id": task_id,
                "item_id": item["item_id"],
                "kind": kind,
                "update_index": update_index,
                "target_index": target_index,
                "d2_score": scores[target_index],
                "d2_top1": int(ranking["ranked_message_indices"][0]),
            }
            s20.append_private(raw_path, row)
            existing[task_id] = row
            del capture_output, captured
            gc.collect()
            __import__("torch").cuda.empty_cache()
            if index % 20 == 0 or index == len(jobs):
                print(json.dumps({"phase": "S20_D2_AUC", "done": index, "total": len(jobs)}), flush=True)
        positive = [float(row["d2_score"]) for row in existing.values() if row["kind"] == "true"]
        negative = [float(row["d2_score"]) for row in existing.values() if row["kind"] == "hardneg"]
        report = {
            "phase": "Supplement20_D2_AUC",
            "positive": len(positive),
            "negative": len(negative),
            "auc": _auc(positive, negative),
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": args.model,
                "gpu_name": __import__("torch").cuda.get_device_name(0),
                "read_heads": len(read_heads),
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        s16._reset_ctx()
        del model
        __import__("torch").cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
