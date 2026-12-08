#!/usr/bin/env python3
"""Run the P1 S11 r/g/user-protection ablations on clue-bearing ReSet items."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s22_f_run, s26_auto38, s31_version

CONDITIONS = {
    "r-e2-g16": {"r": math.e**2, "g": 16, "protected": True},
    "r-e4-g16": {"r": math.e**4, "g": 16, "protected": True},
    "r-inf-g16": {"r": math.inf, "g": 16, "protected": True},
    "r-e4-g1": {"r": math.e**4, "g": 1, "protected": True},
    "r-e4-g4": {"r": math.e**4, "g": 4, "protected": True},
    "r-e4-g16-unprotected": {"r": math.e**4, "g": 16, "protected": False},
}


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _base_row(item, condition, ids, reply, *, elapsed, copied_from=None):
    return {
        "item_id": item["item_id"],
        "base_id": item.get("base_id"),
        "reset_type": item.get("reset_type"),
        "operation": item.get("operation"),
        "ambiguity": item.get("ambiguity"),
        "condition": condition,
        "output_token_ids_private": ids,
        "reply_private": reply,
        "copied_from": copied_from,
        "answer_model_calls": 0 if copied_from else 1,
        "extra_forward_calls": 0,
        "extra_generated_tokens": 0,
        "elapsed_seconds": elapsed,
    }


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S11 requires CUDA_VISIBLE_DEVICES=1")
    items = [
        item
        for item in _read_jsonl(args.items)
        if item.get("reset_type") in set(args.types)
    ]
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            base = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            try:
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none_row = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    condition_started = time.monotonic()
                    ids, reply = s31_version.generate_with_version(
                        model,
                        tokenizer,
                        cache,
                        base,
                        [],
                        g=1,
                        max_new=args.max_new_tokens,
                        eos=eos,
                    )
                    none_row = _base_row(
                        item,
                        "none",
                        ids,
                        reply,
                        elapsed=time.monotonic() - condition_started,
                    )
                    _write(none_path, none_row)
                entries = detections.get(item["item_id"], [])
                rules = s26_auto38._rules(base, entries) if entries else []
                for condition, setting in CONDITIONS.items():
                    path = rows_dir / f"{item_index:03d}_{condition}.json"
                    if path.exists():
                        continue
                    if not rules:
                        row = {
                            **none_row,
                            "condition": condition,
                            "copied_from": "none",
                            "answer_model_calls": 0,
                            "elapsed_seconds": 0.0,
                        }
                    else:
                        links = [s31_version.make_link(rule, setting["r"]) for rule in rules]
                        mask = (
                            s31_version.user_mask_for_prepared(base, device="cuda:0")
                            if setting["protected"]
                            else None
                        )
                        condition_started = time.monotonic()
                        ids, reply = s31_version.generate_with_version(
                            model,
                            tokenizer,
                            cache,
                            base,
                            links,
                            g=setting["g"],
                            max_new=args.max_new_tokens,
                            eos=eos,
                            user_mask=mask,
                            record_user_mask=mask,
                        )
                        row = _base_row(
                            item,
                            condition,
                            ids,
                            reply,
                            elapsed=time.monotonic() - condition_started,
                        )
                    _write(path, row)
            finally:
                del cache, base
            if (item_index + 1) % 10 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "reset_s11_ablation",
                            "done": item_index + 1,
                            "total": len(items),
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(rows_dir.glob("*.json"))]
    with (args.out / "ablation_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "types": list(args.types),
        "conditions": ["none", *CONDITIONS],
        "structure": structure,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "ablation_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--types", nargs="+", default=("T1", "T2", "T7", "T8"))
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
