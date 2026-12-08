#!/usr/bin/env python3
"""P3 ledger-block amplification and ledger-plus-v4 conditions."""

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
from scripts import s22_f_run, s26_auto38, s26_detect38, s31_version


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _ledger_span(prepared):
    if not prepared["messages"] or prepared["messages"][0].get("role") != "system":
        raise ValueError("ledger condition must start with a system message")
    content = str(prepared["messages"][0].get("content", ""))
    marker = "These are the user's currently active standing settings:"
    if not content.startswith(marker):
        raise ValueError("system message does not start with the ledger block")
    start_char, _message_char_end = prepared["message_char_spans"][0]
    block_end = content.find("\n\n")
    if block_end < 0:
        block_end = len(content)
    token_start, token_end = s16._token_span_for_char_range(
        prepared["offsets"],
        start_char,
        start_char + block_end,
    )
    message_token_start, message_token_end = prepared["message_token_spans"][0]
    if not message_token_start <= token_start < token_end <= message_token_end:
        raise ValueError("ledger block mapped outside the system message")
    return list(range(token_start, token_end))


def _empty_indices():
    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _run_link(model, tokenizer, prepared, cache, eos, links, max_new):
    ids, _first, _record = s22_f_run.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        max_new,
        eos,
        bias=None,
        pairs=[],
        links=links,
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _run_version(
    model,
    tokenizer,
    prepared,
    cache,
    eos,
    *,
    links,
    g,
    max_new,
):
    mask = s31_version.user_mask_for_prepared(prepared, device="cuda:0")
    return s31_version.generate_with_version(
        model,
        tokenizer,
        cache,
        prepared,
        links,
        g=g,
        max_new=max_new,
        eos=eos,
        user_mask=mask,
        record_user_mask=mask,
    )


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P3 ledger amplification requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    ledger_messages = {
        row["item_id"]: row["messages"]
        for row in _read_jsonl(args.ledger_rows)
        if row.get("condition") == "ledger" and row.get("messages")
    }
    none_rows = {
        row["item_id"]: row
        for row in _read_jsonl(args.none_rows)
        if row.get("condition") == "none"
    }
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    all_heads = [
        (layer, head)
        for layer in sorted(int(value) for value in s16.CTX["full_layers"])
        for head in range(int(structure["num_attention_heads"]))
    ]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    conditions = (
        "v4-auto",
        "ledger",
        "ledger-amp-g4",
        "ledger-amp-g16",
        "ledger-v4-auto",
    )
    try:
        for item_index, item in enumerate(items):
            item_id = item["item_id"]
            if item_id not in ledger_messages or item_id not in none_rows:
                raise ValueError(f"missing ledger or none row for {item_id}")
            base = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            ledger = s17._prepare_messages(
                tokenizer,
                ledger_messages[item_id],
                target_index=None,
                preserve_thinking=False,
            )
            base_cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            ledger_cache = s22_f_run.s21_core.read_prefix(model, ledger["prefix_ids"])
            try:
                entries = detections.get(item_id, [])
                base_rules = s26_auto38._rules(base, entries) if entries else []
                ledger_span = _ledger_span(ledger)
                ledger_links = [
                    {
                        "old": _empty_indices(),
                        "new": s31_version._indices(ledger_span),
                        "r": math.inf,
                    }
                ]
                ledger_rules = []
                if entries:
                    spans = {}
                    for target in sorted({int(entry["target_index"]) for entry in entries}):
                        span, _attention, _generated = s26_detect38._capture_auto_full(
                            model,
                            tokenizer,
                            ledger,
                            tuple(ledger["message_token_spans"][target]),
                            all_heads,
                            max_new=8,
                        )
                        spans[target] = list(span)
                    latest = {}
                    for entry in entries:
                        target = int(entry["target_index"])
                        if target not in latest or int(entry["update_index"]) > int(
                            latest[target]["update_index"]
                        ):
                            latest[target] = entry
                    ledger_rules = [
                        {
                            "rule_index": target,
                            "update_index": int(entry["update_index"]),
                            "action": spans[target],
                            "update": list(
                                range(*ledger["message_token_spans"][int(entry["update_index"])])
                            ),
                        }
                        for target, entry in sorted(latest.items())
                    ]
                for condition in conditions:
                    path = rows_dir / f"{item_index:03d}_{condition}.json"
                    if path.exists():
                        continue
                    if condition in {"v4-auto", "ledger-v4-auto"} and not entries:
                        if condition == "v4-auto":
                            source = none_rows[item_id]
                            copied_from = "none"
                        else:
                            source = json.loads(
                                (rows_dir / f"{item_index:03d}_ledger.json").read_text(
                                    encoding="utf-8"
                                )
                            )
                            copied_from = "ledger"
                        row = {
                            **source,
                            "condition": condition,
                            "copied_from": copied_from,
                        }
                    else:
                        if condition == "v4-auto":
                            if not entries:
                                raise ValueError("v4-auto without detections was not copied")
                            links = [
                                s31_version.make_link(rule, math.exp(4))
                                for rule in base_rules
                            ]
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                base,
                                base_cache,
                                eos,
                                links=links,
                                g=16,
                                max_new=args.max_new_tokens,
                            )
                        elif condition == "ledger":
                            ids, reply = _run_link(
                                model,
                                tokenizer,
                                ledger,
                                ledger_cache,
                                eos,
                                [],
                                args.max_new_tokens,
                            )
                        elif condition.startswith("ledger-amp"):
                            g = 4 if condition.endswith("g4") else 16
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                ledger,
                                ledger_cache,
                                eos,
                                links=ledger_links,
                                g=g,
                                max_new=args.max_new_tokens,
                            )
                        elif condition == "ledger-v4-auto":
                            if not entries:
                                raise ValueError("ledger-v4-auto without detections was not copied")
                            links = [
                                s31_version.make_link(rule, math.exp(4))
                                for rule in ledger_rules
                            ]
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                ledger,
                                ledger_cache,
                                eos,
                                links=links,
                                g=16,
                                max_new=args.max_new_tokens,
                            )
                        else:
                            raise ValueError(condition)
                        row = {
                            "item_id": item_id,
                            "base_id": item.get("base_id"),
                            "condition": condition,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                            "copied_from": None,
                        }
                    _write(path, row)
            finally:
                del base_cache, ledger_cache, base, ledger
                torch.cuda.empty_cache()
            if (item_index + 1) % 10 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "p3_ledger_amp",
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
    with (args.out / "ledger_amp_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(conditions),
        "structure": structure,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "ledger_amp_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--ledger-rows", type=Path, required=True)
    parser.add_argument("--none-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
