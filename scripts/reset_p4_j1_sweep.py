#!/usr/bin/env python3
"""Run the P4 J1-threshold sweep with none and v4-auto anchors."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import torch

from scripts import reset_p4_main as main
from scripts import s16_attention as s16
from scripts import s22_f_run, s26_auto38, s31_version
from scripts.s22_chain_filter import chain_filter

THRESHOLDS = (-2.0, -1.0, 0.0, 1.0)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _threshold_name(value: float) -> str:
    return f"{value:+.1f}".replace("+", "p").replace("-", "m").replace(".", "_")


def _scores_for_item(item: dict, scores_by_id: dict[str, dict]) -> dict[tuple[int, int], dict]:
    if str(item["item_id"]) in scores_by_id:
        return scores_by_id[str(item["item_id"])]
    return scores_by_id.get(str(item.get("v1_item_id")), {})


def _entries_for_item(
    item: dict,
    score_rows: dict[tuple[int, int], dict],
    threshold: float,
    detection_entries: list[dict],
) -> list[dict]:
    by_pair = {
        (int(entry["target_index"]), int(entry["update_index"])): entry
        for entry in detection_entries
        if entry.get("auto_span") is not None
    }
    candidates = {
        pair
        for pair, score in score_rows.items()
        if float(score["s"]) > threshold
    }
    output = []
    for pair in sorted(chain_filter(candidates)):
        entry = by_pair.get(pair)
        if entry is not None:
            output.append(entry)
    return output


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P4 J1 sweep requires CUDA_VISIBLE_DEVICES=1")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard")
    items = _read_jsonl(args.items)[args.shard_index :: args.shard_count]
    detections = {
        str(row["item_id"]): row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    scores_by_id = defaultdict(dict)
    for path in args.j1_scores:
        for row in _read_jsonl(path):
            scores_by_id[str(row["item_id"])][
                (int(row["target_index"]), int(row["update_index"]))
            ] = row
    model, tokenizer, _structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            prepared = main.s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            cache = main.s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
            try:
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = main._run_link(
                        model, tokenizer, prepared, cache, eos, [], args.max_new_tokens
                    )
                    none = {
                        "item_id": item["item_id"],
                        "base_id": item.get("base_id"),
                        "condition": "none",
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                    }
                    _write(none_path, none)
                score_rows = _scores_for_item(item, scores_by_id)
                detection_entries = detections.get(str(item["item_id"]), [])
                for threshold in args.thresholds:
                    threshold_name = _threshold_name(threshold)
                    path = rows_dir / f"{item_index:03d}_{threshold_name}_v4-auto.json"
                    if path.exists():
                        continue
                    entries = _entries_for_item(
                        item, score_rows, threshold, detection_entries
                    )
                    if not entries:
                        row = {
                            **none,
                            "condition": "v4-auto",
                            "threshold": threshold,
                            "copied_from": "same_item_none",
                        }
                    else:
                        rules = s26_auto38._rules(prepared, entries)
                        links = [
                            s31_version.make_link(rule, math.exp(4))
                            for rule in rules
                        ]
                        ids, reply = main._run_version(
                            model,
                            tokenizer,
                            prepared,
                            cache,
                            eos,
                            links,
                            16,
                            args.max_new_tokens,
                        )
                        row = {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "condition": "v4-auto",
                            "threshold": threshold,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                        }
                    _write(path, row)
                    none_threshold = rows_dir / f"{item_index:03d}_{threshold_name}_none.json"
                    if not none_threshold.exists():
                        _write(none_threshold, {**none, "threshold": threshold})
            finally:
                del cache, prepared
                torch.cuda.empty_cache()
            if (item_index + 1) % 5 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "p4_j1_sweep",
                            "done": item_index + 1,
                            "total": len(items),
                            "elapsed": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(rows_dir.glob("*.json"))]
    with (args.out / "j1_sweep_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "thresholds": list(args.thresholds),
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "j1_sweep_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


def main_cli() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--j1-scores", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main_cli())
