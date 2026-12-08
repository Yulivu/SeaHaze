#!/usr/bin/env python3
"""P3 S11b: g=1/16 and user-protection ablation for R>=4."""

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
    "g1-protected": (1, True),
    "g1-unprotected": (1, False),
    "g16-protected": (16, True),
    "g16-unprotected": (16, False),
}


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S11b requires CUDA_VISIBLE_DEVICES=1")
    items = [item for item in _read_jsonl(args.items) if int(item["r_count"]) >= 4]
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
        for index, item in enumerate(items):
            prepared = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
            try:
                none_path = rows_dir / f"{index:03d}_none.json"
                if none_path.exists():
                    none = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = s31_version.generate_with_version(
                        model,
                        tokenizer,
                        cache,
                        prepared,
                        [],
                        g=1,
                        max_new=args.max_new_tokens,
                        eos=eos,
                    )
                    none = {
                        "item_id": item["item_id"],
                        "base_id": item.get("base_id"),
                        "condition": "none",
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                    }
                    _write(none_path, none)
                entries = detections.get(item["item_id"], [])
                rules = s26_auto38._rules(prepared, entries) if entries else []
                for condition, (g, protected) in CONDITIONS.items():
                    path = rows_dir / f"{index:03d}_{condition}.json"
                    if path.exists():
                        continue
                    if not rules:
                        row = {**none, "condition": condition, "copied_from": "none"}
                    else:
                        links = [
                            s31_version.make_link(rule, math.exp(4))
                            for rule in rules
                        ]
                        mask = (
                            s31_version.user_mask_for_prepared(prepared, device="cuda:0")
                            if protected
                            else None
                        )
                        ids, reply = s31_version.generate_with_version(
                            model,
                            tokenizer,
                            cache,
                            prepared,
                            links,
                            g=g,
                            max_new=args.max_new_tokens,
                            eos=eos,
                            user_mask=mask,
                            record_user_mask=mask,
                        )
                        row = {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "condition": condition,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                        }
                    _write(path, row)
            finally:
                del cache, prepared
                torch.cuda.empty_cache()
            if (index + 1) % 10 == 0 or index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "p3_s11b",
                            "done": index + 1,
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
    with (args.out / "s11b_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": ["none", *CONDITIONS],
        "elapsed_seconds": time.monotonic() - started,
        "structure": structure,
    }
    (args.out / "s11b_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
