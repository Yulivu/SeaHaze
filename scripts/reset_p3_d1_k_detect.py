#!/usr/bin/env python3
"""P3 D-1 candidate-count scan using saved profiles and J1 scoring."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from scripts import reset_s6_detect
from scripts import s16_attention as s16


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _jobs_for_k(items, profile_root: Path, k: int):
    jobs = []
    seen = set()
    for item in items:
        profile = json.loads(
            reset_s6_detect._profile_path(profile_root, item["item_id"]).read_text(encoding="utf-8")
        )
        for update in reset_s6_detect._scan_indices(item):
            for rank, row in enumerate(
                reset_s6_detect.s26_detect38._rank(profile, "all", update)[:k],
                start=1,
            ):
                target = int(row["message_index"])
                key = (item["item_id"], target, update)
                if key in seen:
                    continue
                seen.add(key)
                jobs.append(
                    {
                        "item_id": item["item_id"],
                        "operation": item["operation"],
                        "target_index": target,
                        "update_index": update,
                        "target_rank": rank,
                        "target_text_private": str(item["messages"][target]["content"]),
                        "update_text_private": str(item["messages"][update]["content"]),
                    }
                )
    return jobs


def _seed_files(out: Path, j1_source: Path, auto_span_source: Path) -> None:
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    target_j1 = out / "j1_scores_private.jsonl"
    if not target_j1.exists():
        shutil.copyfile(j1_source, target_j1)
        os.chmod(target_j1, 0o600)
    target_spans = out / "auto_spans_private.json"
    if not target_spans.exists():
        payload = json.loads(auto_span_source.read_text(encoding="utf-8"))
        target_spans.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        os.chmod(target_spans, 0o600)


def _detection_metrics(items, detected):
    by_id = {row["item_id"]: row for row in detected}
    changed = [item for item in items if item["operation"] in {"revoke", "revise"}]
    truth_total = 0
    matched = 0
    predicted_total = 0
    predicted_correct = 0
    by_type = {}
    for reset_type in sorted({item["reset_type"] for item in items}):
        selected = [item for item in items if item["reset_type"] == reset_type]
        selected_changed = [item for item in selected if item in changed]
        type_truth = 0
        type_match = 0
        type_pred = 0
        type_correct = 0
        for item in selected:
            truth = {
                (int(event["setting_message_index"]), int(event["update_message_index"]))
                for event in item.get("event_positions", [])
                if event.get("setting_message_index") is not None
                and event.get("update_message_index") is not None
            }
            predicted = {
                (int(entry["target_index"]), int(entry["update_index"]))
                for entry in by_id[item["item_id"]].get("detections_private", [])
            }
            type_pred += len(predicted)
            type_correct += len(predicted & truth)
            if item in selected_changed:
                type_truth += len(truth)
                type_match += len(truth & predicted)
        truth_total += type_truth
        matched += type_match
        predicted_total += type_pred
        predicted_correct += type_correct
        by_type[reset_type] = {
            "changed_truth_pairs": type_truth,
            "matched_pairs": type_match,
            "exact_pair_recall": type_match / type_truth if type_truth else None,
            "predicted_pairs": type_pred,
            "pair_precision": type_correct / type_pred if type_pred else None,
        }
    return {
        "changed_truth_pairs": truth_total,
        "matched_pairs": matched,
        "exact_pair_recall": matched / truth_total if truth_total else None,
        "predicted_pairs": predicted_total,
        "pair_precision": predicted_correct / predicted_total if predicted_total else None,
        "by_type": by_type,
    }


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P3 K scan requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard index/count")
    items = items[args.shard_index :: args.shard_count]
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    all_heads = [
        (layer, head)
        for layer in sorted(int(value) for value in s16.CTX["full_layers"])
        for head in range(int(structure["num_attention_heads"]))
    ]
    report = {"k_values": {}, "structure": structure}
    try:
        for k in args.k_values:
            out = args.out / f"k{k}"
            _seed_files(out, args.j1_source, args.auto_span_source)
            jobs = _jobs_for_k(items, args.profile_root, k)
            scores = reset_s6_detect._score_jobs(
                model,
                tokenizer,
                jobs,
                out,
                args.batch_size,
            )
            pairs = reset_s6_detect._filtered(items, scores, args.threshold)
            reset_s6_detect._auto_spans(
                model,
                tokenizer,
                items,
                pairs,
                all_heads,
                out,
            )
            spans = json.loads(
                (out / "auto_spans_private.json").read_text(encoding="utf-8")
            )
            detected = reset_s6_detect._enrich(items, pairs, spans)
            with (out / "detections_private.jsonl").open("w", encoding="utf-8") as handle:
                os.chmod(handle.name, 0o600)
                for row in detected:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            report["k_values"][str(k)] = {
                "jobs": len(jobs),
                "scored_pairs": len(scores),
                "metrics": _detection_metrics(items, detected),
            }
    finally:
        del model
        torch.cuda.empty_cache()
        s16._reset_ctx()
    (args.out / "k_scan_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--j1-source", type=Path, required=True)
    parser.add_argument("--auto-span-source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k-values", type=int, nargs="+", default=(4, 8))
    parser.add_argument("--threshold", type=float, default=-2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
