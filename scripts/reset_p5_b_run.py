#!/usr/bin/env python3
"""P5 core reproduction run: eight conditions, one item shard."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from scripts import reset_p4_main as p4
from scripts import s16_attention as s16
from scripts import s22_f_run, s24_replay, s31_version
from seahaze.reset.conditions import given_positions

CONDITIONS = (
    "none",
    "latest",
    "ledger",
    "v4-auto",
    "CICM-extended-auto",
    "VS-inf",
    "v4-given",
    "v4-random-20261209",
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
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
        raise RuntimeError("P5 B requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)[args.shard_index :: args.shard_count]
    detections = {
        str(row["item_id"]): row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    ledger_rows = {
        str(row["item_id"]): row["messages"]
        for row in _read_jsonl(args.ledger_rows)
        if row.get("condition") == "ledger"
    }
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    all_heads = {layer: set(range(int(structure["num_attention_heads"]))) for layer in full_layers}
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            entries = detections.get(str(item["item_id"]), [])
            base = p4.s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            base_cache = p4.s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            try:
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = p4._run_link(
                        model, tokenizer, base, base_cache, eos, [], args.max_new_tokens
                    )
                    none = {
                        "item_id": item["item_id"],
                        "base_id": item.get("base_id"),
                        "condition": "none",
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                    }
                    _write(none_path, none)
                for condition in CONDITIONS:
                    path = rows_dir / f"{item_index:03d}_{condition}.json"
                    if path.exists() or condition == "none":
                        continue
                    ledger_messages = ledger_rows.get(str(item["item_id"]))
                    if condition == "ledger":
                        if ledger_messages is None:
                            raise ValueError(f"missing ledger for {item['item_id']}")
                        prepared = p4.s17._prepare_messages(
                            tokenizer,
                            ledger_messages,
                            target_index=None,
                            preserve_thinking=False,
                        )
                        cache = p4.s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                        try:
                            ids, reply = p4._run_link(
                                model, tokenizer, prepared, cache, eos, [], args.max_new_tokens
                            )
                        finally:
                            del cache, prepared
                    elif condition == "latest":
                        prepared = p4.s17._prepare_messages(
                            tokenizer,
                            p4._latest_messages(item),
                            target_index=None,
                            preserve_thinking=False,
                        )
                        cache = p4.s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                        try:
                            ids, reply = p4._run_link(
                                model, tokenizer, prepared, cache, eos, [], args.max_new_tokens
                            )
                        finally:
                            del cache, prepared
                    elif condition == "v4-auto":
                        if not entries:
                            ids, reply = none["output_token_ids_private"], none["reply_private"]
                        else:
                            rules = p4.s26_auto38._rules(base, entries)
                            ids, reply = p4._run_version(
                                model, tokenizer, base, base_cache, eos,
                                [s31_version.make_link(rule, math.exp(4)) for rule in rules],
                                16, args.max_new_tokens,
                            )
                    elif condition == "CICM-extended-auto":
                        if not entries:
                            ids, reply = none["output_token_ids_private"], none["reply_private"]
                        else:
                            rules = p4.s26_auto38._rules(base, entries)
                            spans = p4.s29_methods._capture_spans(base, rules)
                            store = p4.s29_methods._capture_logit_store(
                                model, base, spans, prefix_cache=base_cache
                            )
                            bias = p4.s29_methods._cicm_bias(
                                prepared=base,
                                rules=rules,
                                logit_store=store,
                                multiplier=8,
                                selected_heads=all_heads,
                                full_layers=full_layers,
                            )
                            ids, reply = p4.s29_methods._decode_cicm(
                                model, tokenizer, base, bias, eos,
                                base_cache=base_cache, last_only=False,
                            )
                    elif condition == "VS-inf":
                        if not entries:
                            ids, reply = none["output_token_ids_private"], none["reply_private"]
                        else:
                            rules = p4.s26_auto38._rules(base, entries)
                            ids, reply = p4._run_link(
                                model, tokenizer, base, base_cache, eos,
                                [s24_replay._rule_link(rule, "b", 1.0, "cuda:0") for rule in rules],
                                args.max_new_tokens,
                            )
                    elif condition == "v4-given":
                        pos = given_positions(item)
                        if (
                            item["operation"] not in {"revoke", "revise"}
                            or pos["setting_message_index"] is None
                            or pos["update_message_index"] is None
                        ):
                            ids, reply = none["output_token_ids_private"], none["reply_private"]
                        else:
                            links = [
                                {
                                    "old": p4._indices(
                                        p4._span(base, pos["setting_message_index"])
                                    ),
                                    "new": p4._indices(
                                        p4._span(base, pos["update_message_index"])
                                    ),
                                    "r": math.exp(4),
                                }
                            ]
                            ids, reply = p4._run_version(
                                model, tokenizer, base, base_cache, eos, links, 16, args.max_new_tokens
                            )
                    elif condition == "v4-random-20261209":
                        if not entries:
                            ids, reply = none["output_token_ids_private"], none["reply_private"]
                        else:
                            links = p4._random_links(base, entries, 20261209, given=False)
                            ids, reply = p4._run_version(
                                model, tokenizer, base, base_cache, eos, links, 16, args.max_new_tokens
                            )
                    else:
                        raise ValueError(condition)
                    _write(
                        path,
                        {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "condition": condition,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                        },
                    )
            finally:
                del base_cache, base
                torch.cuda.empty_cache()
            if (item_index + 1) % 5 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "p5_b_run",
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
    with (args.out / "p5_b_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(CONDITIONS),
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "p5_b_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--ledger-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
