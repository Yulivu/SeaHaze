#!/usr/bin/env python3
"""Evaluate frozen P9 M2 LoRA classifiers on T-dev or T-hard."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from scripts.reset_p9_evaluate import _saved_pair_predictions
from scripts.reset_p9_m2_train import (
    _load_adapter,
    _pair_scores,
    _setting_scores,
)
from seahaze.reset.p9_data import (
    build_history_records,
    detector_metrics,
    locate_pairs,
    read_jsonl,
    setting_detection_metrics,
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P9 M2 evaluation requires CUDA_VISIBLE_DEVICES=1")
    thresholds = json.loads((args.artifacts / "thresholds.json").read_text(encoding="utf-8"))
    if thresholds.get("test_sets_seen") != 0:
        raise RuntimeError("refusing to evaluate after thresholds were exposed to a test set")
    items = read_jsonl(args.items)
    histories, history_report = build_history_records(items)
    device = torch.device("cuda:0")

    setting_started = time.monotonic()
    model, tokenizer = _load_adapter(args.model, args.artifacts / "setting_adapter", device)
    setting_scores = _setting_scores(
        histories,
        model,
        tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.setting_max_length,
        device=device,
    )
    del model
    torch.cuda.empty_cache()
    setting_elapsed = time.monotonic() - setting_started

    pair_started = time.monotonic()
    model, tokenizer = _load_adapter(args.model, args.artifacts / "pair_adapter", device)
    pair_scores = _pair_scores(
        histories,
        model,
        tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.pair_max_length,
        device=device,
    )
    del model
    torch.cuda.empty_cache()
    pair_elapsed = time.monotonic() - pair_started

    predictions = {
        history.history_id: locate_pairs(
            history,
            setting_scores[history.history_id],
            pair_scores[history.history_id],
            setting_threshold=float(thresholds["setting_threshold"]),
            pair_threshold=float(thresholds["pair_threshold"]),
        )
        for history in histories
    }
    candidate_counts = {
        history.history_id: sum(
            score >= float(thresholds["setting_threshold"])
            for score in setting_scores[history.history_id].values()
        )
        for history in histories
    }
    detector = detector_metrics(
        histories,
        predictions,
        candidate_counts=candidate_counts,
    )
    setting_metrics = setting_detection_metrics(
        histories,
        setting_scores,
        float(thresholds["setting_threshold"]),
    )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(
        args.out / f"{args.name}_pairs_private.jsonl",
        [
            {
                "history_id": history.history_id,
                "base_id": history.base_id,
                "pairs_private": sorted(predictions[history.history_id]),
            }
            for history in histories
        ],
    )
    comparisons = {}
    comparison_sources = {}
    for name, path, key in (
        ("d1", args.d1, "detections_private"),
        ("a1", args.a1, "pairs_private"),
    ):
        if path is None:
            continue
        values, source = _saved_pair_predictions(histories, read_jsonl(path), key=key)
        comparisons[name] = detector_metrics(
            histories,
            values,
            candidate_counts=candidate_counts,
        )
        comparison_sources[name] = source
    user_messages = sum(len(history.user_indices) for history in histories)
    pair_calls = sum(len(value) for value in pair_scores.values())
    gate = {
        "precision": detector["pair_precision"],
        "recall": detector["exact_pair_recall"],
        "required_precision": 0.8,
        "required_recall": 0.5,
        "passed": (
            detector["pair_precision"] is not None
            and detector["exact_pair_recall"] is not None
            and detector["pair_precision"] >= 0.8
            and detector["exact_pair_recall"] >= 0.5
        ),
    }
    report = {
        "run_name": args.name,
        "backend": "m2_lora",
        "items": len(items),
        "history_build": history_report,
        "thresholds_frozen": {
            "setting": thresholds["setting_threshold"],
            "pair": thresholds["pair_threshold"],
        },
        "detector": detector,
        "setting_detection": setting_metrics,
        "comparisons": comparisons,
        "comparison_sources": comparison_sources,
        "gate": gate,
        "cost": {
            "user_messages": user_messages,
            "setting_forward_calls": user_messages,
            "pair_forward_calls": pair_calls,
            "total_forward_calls": user_messages + pair_calls,
            "setting_forward_calls_per_history": user_messages / len(histories),
            "pair_forward_calls_per_history": pair_calls / len(histories),
            "setting_elapsed_seconds": setting_elapsed,
            "pair_elapsed_seconds": pair_elapsed,
            "seconds_per_user_message": setting_elapsed / user_messages,
            "seconds_per_pair_call": pair_elapsed / pair_calls,
            "cacheable": {
                "setting_classifier": "at each user-message arrival",
                "pair_classifier": "at each later user-message arrival against current candidates",
                "answer_time_extra_forward_calls": 0,
            },
        },
    }
    _write_json(args.out / f"{args.name}_evaluation.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", choices=("tdev", "thard"), required=True)
    parser.add_argument("--d1", type=Path)
    parser.add_argument("--a1", type=Path)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--setting-max-length", type=int, default=384)
    parser.add_argument("--pair-max-length", type=int, default=768)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
