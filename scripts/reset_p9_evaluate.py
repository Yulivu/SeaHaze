#!/usr/bin/env python3
"""Evaluate frozen P9 M1 on T-dev or T-hard and compare saved D-1/A1 pairs."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from scripts.reset_p9_m1_train import (
    _load_classifier,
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


def _saved_pair_predictions(
    histories,
    rows: list[dict],
    *,
    key: str,
) -> tuple[dict[str, set[tuple[int, int]]], dict]:
    item_history = {
        item_id: history.history_id
        for history in histories
        for item_id in history.item_ids
    }
    grouped = defaultdict(list)
    unknown_rows = 0
    for row in rows:
        history_id = item_history.get(str(row.get("item_id")))
        if history_id is None:
            unknown_rows += 1
            continue
        pairs = set()
        for pair in row.get(key, []):
            if isinstance(pair, dict):
                pairs.add((int(pair["target_index"]), int(pair["update_index"])))
            else:
                pairs.add((int(pair[0]), int(pair[1])))
        grouped[history_id].append(pairs)
    output = {}
    inconsistent = 0
    for history in histories:
        values = grouped.get(history.history_id, [])
        if not values:
            output[history.history_id] = set()
            continue
        union = set().union(*values)
        if any(value != values[0] for value in values[1:]):
            inconsistent += 1
        output[history.history_id] = union
    return output, {
        "rows": len(rows),
        "unknown_rows": unknown_rows,
        "histories_with_rows": sum(bool(values) for values in grouped.values()),
        "inconsistent_histories": inconsistent,
        "pair_value_counts": dict(
            sorted(Counter(len(value) for values in grouped.values() for value in values).items())
        ),
    }


def run(args: argparse.Namespace) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P9 evaluation requires CUDA_VISIBLE_DEVICES=1")
    thresholds = json.loads((args.artifacts / "thresholds.json").read_text(encoding="utf-8"))
    if thresholds.get("test_sets_seen") != 0:
        raise RuntimeError("refusing to evaluate after thresholds were already exposed to a test set")
    histories, history_report = build_history_records(read_jsonl(args.items))
    if not histories:
        raise ValueError("evaluation items produced no valid histories")
    device = torch.device("cuda:0")

    started = time.monotonic()
    setting_model, setting_tokenizer = _load_classifier(
        args.artifacts / "setting_classifier",
        device,
    )
    setting_scores = _setting_scores(
        histories,
        setting_model,
        setting_tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.setting_max_length,
        device=device,
    )
    del setting_model
    torch.cuda.empty_cache()
    setting_elapsed = time.monotonic() - started

    pair_started = time.monotonic()
    pair_model, pair_tokenizer = _load_classifier(args.artifacts / "pair_classifier", device)
    pair_scores = _pair_scores(
        histories,
        pair_model,
        pair_tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.pair_max_length,
        device=device,
    )
    del pair_model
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
    _write_jsonl(
        args.out / f"{args.name}_setting_scores_private.jsonl",
        [
            {
                "history_id": history.history_id,
                "scores_private": setting_scores[history.history_id],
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
    pair_forward_calls = sum(len(values) for values in pair_scores.values())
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
        "items": len(read_jsonl(args.items)),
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
            "pair_forward_calls": pair_forward_calls,
            "total_forward_calls": user_messages + pair_forward_calls,
            "setting_forward_calls_per_history": (
                user_messages / len(histories) if histories else None
            ),
            "pair_forward_calls_per_history": (
                pair_forward_calls / len(histories) if histories else None
            ),
            "setting_elapsed_seconds": setting_elapsed,
            "pair_elapsed_seconds": pair_elapsed,
            "seconds_per_user_message": (
                setting_elapsed / user_messages if user_messages else None
            ),
            "seconds_per_pair_call": (
                pair_elapsed / pair_forward_calls if pair_forward_calls else None
            ),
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
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", choices=("tdev", "thard"), required=True)
    parser.add_argument("--d1", type=Path)
    parser.add_argument("--a1", type=Path)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--setting-max-length", type=int, default=256)
    parser.add_argument("--pair-max-length", type=int, default=512)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
