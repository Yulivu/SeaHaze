#!/usr/bin/env python3
"""P3 B4: repeat stage-B pair judging with Gemma on 30 fixed histories."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts import s20_lookback_common, s27_recheck
from scripts.reset_p3_pair_detector import _histories, _metrics, _metrics_by
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _select_pairs(scores, history_id, threshold):
    by_setting = {}
    for (candidate_history, setting, _update), row in scores.items():
        if candidate_history != history_id:
            continue
        current = by_setting.get(setting)
        if current is None or float(row["score"]) > float(current["score"]):
            by_setting[setting] = row
    return {
        (setting, int(row["update_index"]))
        for setting, row in by_setting.items()
        if float(row["score"]) > threshold
    }


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    histories, item_history = _histories(items)
    history_by_id = {history["history_id"]: history for history in histories}
    qwen_scores = {
        (row["history_id"], int(row["setting_index"]), int(row["update_index"])): row
        for row in _read_jsonl(args.qwen_scores)
    }
    stage_a = {
        (row["history_id"], int(row["message_index"])): row
        for row in _read_jsonl(args.stage_a)
    }
    truth_by_history = {}
    items_by_history = {}
    for item in items:
        history_id = item_history[item["item_id"]]
        items_by_history.setdefault(history_id, []).append(item)
        truth_by_history.setdefault(history_id, set())
        for event in item.get("event_positions", []):
            if (
                event.get("setting_message_index") is not None
                and event.get("update_message_index") is not None
            ):
                truth_by_history[history_id].add(
                    (
                        int(event["setting_message_index"]),
                        int(event["update_message_index"]),
                    )
                )
    selected_ids = [
        history["history_id"]
        for history in histories
        if truth_by_history[history["history_id"]]
    ][: args.history_count]
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
        )
    )
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(provider.tokenizer)
    if overlap:
        raise RuntimeError("yes/no first-token classes overlap")
    candidates = {}
    for history_id in selected_ids:
        values = [
            row
            for (candidate_history, _index), row in stage_a.items()
            if candidate_history == history_id
        ]
        candidates[history_id] = sorted(
            values,
            key=lambda row: (-float(row["score"]), int(row["message_index"])),
        )[: args.candidate_count]
    jobs = []
    for history_id in selected_ids:
        history = history_by_id[history_id]
        for candidate in candidates[history_id]:
            setting = int(candidate["message_index"])
            for update, message in enumerate(history["messages"]):
                if update <= setting or message.get("role") != "user":
                    continue
                jobs.append(
                    {
                        "item_id": f"{history_id}|{setting}|{update}",
                        "history_id": history_id,
                        "setting_index": setting,
                        "update_index": update,
                        "messages": [
                            {
                                "role": "user",
                                "content": s20_lookback_common.judge_prompt(
                                    "J1",
                                    str(history["messages"][setting].get("content", "")),
                                    str(message.get("content", "")),
                                ),
                            }
                        ],
                    }
                )
    gemma_scores = {}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    score_path = args.out / "gemma_stage_b_scores_private.jsonl"
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start : start + args.batch_size]
        results = provider.first_token_choice_scores(
            batch,
            positive_ids=yes_ids,
            negative_ids=no_ids,
        )
        with score_path.open("a", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for job, result in zip(batch, results, strict=True):
                row = {**job, "score": float(result["score"])}
                gemma_scores[
                    (row["history_id"], int(row["setting_index"]), int(row["update_index"]))
                ] = row
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(
            json.dumps(
                {
                    "phase": "b4_gemma_stage_b",
                    "done": min(start + len(batch), len(jobs)),
                    "total": len(jobs),
                }
            ),
            flush=True,
        )
    sample_items = [
        item
        for history_id in selected_ids
        for item in items_by_history[history_id]
    ]
    qwen_pairs = {
        history_id: _select_pairs(qwen_scores, history_id, args.threshold)
        for history_id in selected_ids
    }
    gemma_pairs = {
        history_id: _select_pairs(gemma_scores, history_id, args.threshold)
        for history_id in selected_ids
    }
    qwen_by_item = {item["item_id"]: qwen_pairs[item_history[item["item_id"]]] for item in sample_items}
    gemma_by_item = {item["item_id"]: gemma_pairs[item_history[item["item_id"]]] for item in sample_items}
    report = {
        "histories": len(selected_ids),
        "history_ids_private": selected_ids,
        "items": len(sample_items),
        "jobs": len(jobs),
        "threshold": args.threshold,
        "qwen": {
            **_metrics(sample_items, qwen_by_item),
            "by_type": _metrics_by(sample_items, qwen_by_item, "reset_type"),
        },
        "gemma": {
            **_metrics(sample_items, gemma_by_item),
            "by_type": _metrics_by(sample_items, gemma_by_item, "reset_type"),
        },
    }
    (args.out / "b4_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--stage-a", type=Path, required=True)
    parser.add_argument("--qwen-scores", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history-count", type=int, default=30)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=-2.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
