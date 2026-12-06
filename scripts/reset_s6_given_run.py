#!/usr/bin/env python3
"""Run none, v4-given, and explicit with frozen HF v4 attention."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s30_final, s31_version
from seahaze.reset.conditions import explicit_messages


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _span(prepared, index):
    start, end = prepared["message_token_spans"][int(index)]
    if end <= start:
        raise ValueError("empty setting/update span")
    return list(range(int(start), int(end)))


def _run_item(model, tokenizer, item, eos, max_new_tokens):
    indexes = item["positions"]
    setting_index = indexes["setting_message_index"]
    update_index = indexes["update_message_index"]
    if update_index is None:
        raise ValueError("given v4 requires an update")
    rows = []
    base = s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )
    cache = s30_final.s21_core.read_prefix(model, base["prefix_ids"])
    try:
        ids, reply = s30_final._run_link(model, tokenizer, base, cache, eos, None, [])
        rows.append(
            {
                "item_id": item["item_id"],
                "condition": "none",
                "output_token_ids_private": ids,
                "reply_private": reply,
            }
        )
        links = [
            {
                "old": s31_version._indices(_span(base, setting_index)),
                "new": s31_version._indices(_span(base, update_index)),
                "r": math.exp(4),
            }
        ]
        user_mask = s31_version.user_mask_for_prepared(base, device="cuda:0")
        ids_v4, reply_v4 = s31_version.generate_with_version(
            model,
            tokenizer,
            cache,
            base,
            links,
            g=16,
            max_new=max_new_tokens,
            eos=eos,
            user_mask=user_mask,
            record_user_mask=user_mask,
        )
        rows.append(
            {
                "item_id": item["item_id"],
                "condition": "v4-given",
                "output_token_ids_private": ids_v4,
                "reply_private": reply_v4,
            }
        )
    finally:
        del cache, base
    explicit = explicit_messages(item)
    prepared_explicit = s17._prepare_messages(
        tokenizer,
        explicit,
        target_index=None,
        preserve_thinking=False,
    )
    cache_explicit = s30_final.s21_core.read_prefix(model, prepared_explicit["prefix_ids"])
    try:
        ids_exp, reply_exp = s30_final._run_link(
            model, tokenizer, prepared_explicit, cache_explicit, eos, None, []
        )
        rows.append(
            {
                "item_id": item["item_id"],
                "condition": "explicit",
                "output_token_ids_private": ids_exp,
                "reply_private": reply_exp,
            }
        )
    finally:
        del cache_explicit, prepared_explicit
    return rows


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("RESET given-position run requires CUDA_VISIBLE_DEVICES=1")
    items = [
        item
        for item in _read_jsonl(args.items)
        if item.get("operation") in {"revoke", "revise"}
    ]
    from scripts.s22_f_run import _load_runtime

    model, tokenizer, structure = _load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    rows = []
    try:
        for index, item in enumerate(items, start=1):
            rows.extend(_run_item(model, tokenizer, item, eos, args.max_new_tokens))
            if index % 10 == 0 or index == len(items):
                print(json.dumps({"phase": "reset_s6_given", "done": index, "total": len(items)}), flush=True)
    finally:
        del model
        torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "given_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": ["none", "v4-given", "explicit"],
        "structure": structure,
    }
    (args.out / "given_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
