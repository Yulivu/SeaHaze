#!/usr/bin/env python3
"""Run P3 dev-v2 HF conditions in one process."""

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
from scripts import s22_f_run, s26_auto38, s29_methods, s31_version
from seahaze.reset.conditions import explicit_messages, given_positions
from seahaze.reset.ledger import ledger_messages

CONDITIONS = (
    "none",
    "explicit",
    "ledger",
    "v4-auto",
    "v4-given",
    "CICM-extended-auto",
)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _ledger_entries(messages):
    system = messages[0]
    if system.get("role") != "system":
        raise ValueError("ledger row must start with a system message")
    lines = str(system.get("content", "")).splitlines()
    return [
        line[2:].strip()
        for line in lines
        if line.startswith("- ") and line[2:].strip()
    ]


def _span(prepared, index):
    return list(range(*prepared["message_token_spans"][int(index)]))


def _prepare(tokenizer, messages):
    return s17._prepare_messages(
        tokenizer,
        messages,
        target_index=None,
        preserve_thinking=False,
    )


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


def _run_version(model, tokenizer, prepared, cache, eos, links, max_new):
    mask = s31_version.user_mask_for_prepared(prepared, device="cuda:0")
    return s31_version.generate_with_version(
        model,
        tokenizer,
        cache,
        prepared,
        links,
        g=16,
        max_new=max_new,
        eos=eos,
        user_mask=mask,
        record_user_mask=mask,
    )


def _row(item, condition, ids, reply, *, copied_from=None):
    return {
        "item_id": item["item_id"],
        "v1_item_id": item.get("v1_item_id"),
        "base_id": item.get("base_id"),
        "condition": condition,
        "output_token_ids_private": ids,
        "reply_private": reply,
        "copied_from": copied_from,
    }


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P3 v2 HF requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    ledger_rows = {
        row["item_id"]: row
        for row in _read_jsonl(args.ledger_rows)
        if row.get("condition") == "ledger"
    }
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    extended_heads = {
        layer: set(range(int(structure["num_attention_heads"])))
        for layer in full_layers
    }
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            entries = detections.get(item["item_id"], [])
            v1_id = item.get("v1_item_id")
            if v1_id not in ledger_rows:
                raise ValueError(f"missing v1 ledger row for {v1_id}")
            ledger_values = _ledger_entries(ledger_rows[v1_id]["messages"])
            message_variants = {
                "none": item["messages"],
                "ledger": ledger_messages(item["messages"], ledger_values),
            }
            if item["operation"] in {"revoke", "revise"}:
                message_variants["explicit"] = explicit_messages(item)
            for condition in CONDITIONS:
                path = rows_dir / f"{item_index:03d}_{condition}.json"
                if path.exists():
                    continue
                if condition == "v4-auto" and not entries:
                    source = json.loads(
                        (rows_dir / f"{item_index:03d}_none.json").read_text(encoding="utf-8")
                    )
                    row = {
                        **source,
                        "condition": condition,
                        "copied_from": "none",
                    }
                elif condition == "CICM-extended-auto" and not entries:
                    source = json.loads(
                        (rows_dir / f"{item_index:03d}_none.json").read_text(encoding="utf-8")
                    )
                    row = {
                        **source,
                        "condition": condition,
                        "copied_from": "none",
                    }
                elif condition == "v4-given":
                    positions = given_positions(item)
                    target = positions["setting_message_index"]
                    update = positions["update_message_index"]
                    if (
                        item["operation"] not in {"revoke", "revise"}
                        or target is None
                        or update is None
                    ):
                        source = json.loads(
                            (rows_dir / f"{item_index:03d}_none.json").read_text(encoding="utf-8")
                        )
                        row = {
                            **source,
                            "condition": condition,
                            "copied_from": "none_not_applicable",
                        }
                    else:
                        prepared = _prepare(tokenizer, item["messages"])
                        cache = s22_f_run.s21_core.read_prefix(
                            model,
                            prepared["prefix_ids"],
                        )
                        try:
                            links = [
                                {
                                    "old": s31_version._indices(_span(prepared, target)),
                                    "new": s31_version._indices(_span(prepared, update)),
                                    "r": math.exp(4),
                                }
                            ]
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                prepared,
                                cache,
                                eos,
                                links,
                                args.max_new_tokens,
                            )
                        finally:
                            del cache, prepared
                        row = _row(item, condition, ids, reply)
                elif condition == "explicit" and item["operation"] not in {"revoke", "revise"}:
                    source = json.loads(
                        (rows_dir / f"{item_index:03d}_none.json").read_text(encoding="utf-8")
                    )
                    row = {
                        **source,
                        "condition": condition,
                        "copied_from": "none_not_applicable",
                    }
                else:
                    messages = message_variants[condition] if condition in message_variants else item["messages"]
                    prepared = _prepare(tokenizer, messages)
                    cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                    try:
                        if condition in {"none", "explicit", "ledger"}:
                            ids, reply = _run_link(
                                model,
                                tokenizer,
                                prepared,
                                cache,
                                eos,
                                [],
                                args.max_new_tokens,
                            )
                        elif condition == "v4-auto":
                            rules = s26_auto38._rules(prepared, entries)
                            links = [
                                s31_version.make_link(rule, math.exp(4))
                                for rule in rules
                            ]
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                prepared,
                                cache,
                                eos,
                                links,
                                args.max_new_tokens,
                            )
                        elif condition == "CICM-extended-auto":
                            rules = s26_auto38._rules(prepared, entries)
                            spans = s29_methods._capture_spans(prepared, rules)
                            logit_store = s29_methods._capture_logit_store(
                                model,
                                prepared,
                                spans,
                                prefix_cache=cache,
                            )
                            bias = s29_methods._cicm_bias(
                                prepared=prepared,
                                rules=rules,
                                logit_store=logit_store,
                                multiplier=8,
                                selected_heads=extended_heads,
                                full_layers=full_layers,
                            )
                            ids, reply = s29_methods._decode_cicm(
                                model,
                                tokenizer,
                                prepared,
                                bias,
                                eos,
                                base_cache=cache,
                                last_only=False,
                            )
                        else:
                            raise ValueError(condition)
                    finally:
                        del cache, prepared
                    row = _row(item, condition, ids, reply)
                _write(path, row)
            if (item_index + 1) % 10 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "p3_v2_hf",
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
    with (args.out / "v2_hf_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(CONDITIONS),
        "structure": structure,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "v2_hf_metrics.json").write_text(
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
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
