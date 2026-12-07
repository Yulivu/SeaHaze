#!/usr/bin/env python3
"""Run frozen HF conditions for the ReSet S6b 300-item subset."""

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
from scripts import s22_f_run, s24_replay, s26_auto38, s29_methods, s31_version
from seahaze.reset.conditions import explicit_messages, given_positions


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _span(prepared, index) -> list[int]:
    start, end = prepared["message_token_spans"][int(index)]
    return list(range(int(start), int(end)))


def _base_row(item, condition, ids, reply, *, detected=False, detection_count=0, copied_from=None):
    return {
        "item_id": item["item_id"],
        "base_id": item.get("base_id"),
        "condition": condition,
        "output_token_ids_private": ids,
        "reply_private": reply,
        "detected": bool(detected),
        "detection_count": int(detection_count),
        "copied_from": copied_from,
    }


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


def _run_version(model, tokenizer, prepared, cache, links, eos, max_new, protected):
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
        user_mask=mask if protected else None,
        record_user_mask=mask,
    )


def _prepare(tokenizer, messages):
    return s17._prepare_messages(
        tokenizer,
        messages,
        target_index=None,
        preserve_thinking=False,
    )


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S6b HF run requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    none_by_id = (
        {
            row["item_id"]: row
            for row in _read_jsonl(args.none_rows)
            if row.get("condition") == "none"
        }
        if args.none_rows
        else {}
    )
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            entries = detections.get(item["item_id"], [])
            base = _prepare(tokenizer, item["messages"])
            cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            try:
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if item["item_id"] in none_by_id:
                    none_row = none_by_id[item["item_id"]]
                elif none_path.exists():
                    none_row = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _run_link(model, tokenizer, base, cache, eos, [], args.max_new_tokens)
                    none_row = _base_row(item, "none", ids, reply)
                    _write_row(none_path, none_row)

                rules = s26_auto38._rules(base, entries) if entries else []
                for condition in args.conditions:
                    if condition == "none":
                        continue
                    path = rows_dir / f"{item_index:03d}_{condition}.json"
                    if path.exists():
                        continue
                    if condition == "explicit":
                        if item["operation"] not in {"revoke", "revise"}:
                            row = {**none_row, "condition": "explicit", "copied_from": "none_not_applicable"}
                        else:
                            prepared = _prepare(tokenizer, explicit_messages(item))
                            explicit_cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                            try:
                                ids, reply = _run_link(
                                    model,
                                    tokenizer,
                                    prepared,
                                    explicit_cache,
                                    eos,
                                    [],
                                    args.max_new_tokens,
                                )
                            finally:
                                del explicit_cache, prepared
                            row = _base_row(item, "explicit", ids, reply, detected=True)
                    elif condition in {"v4-auto", "v4-given", "VS-inf", "InstABoost-auto"} and not entries:
                        row = {**none_row, "condition": condition, "copied_from": "none"}
                    elif condition == "v4-auto":
                        links = [s31_version.make_link(rule, math.exp(4)) for rule in rules]
                        ids, reply = _run_version(
                            model,
                            tokenizer,
                            base,
                            cache,
                            links,
                            eos,
                            args.max_new_tokens,
                            protected=True,
                        )
                        row = _base_row(item, condition, ids, reply, detected=True, detection_count=len(entries))
                    elif condition == "v4-given":
                        positions = given_positions(item)
                        setting_index = positions["setting_message_index"]
                        update_index = positions["update_message_index"]
                        if (
                            item["operation"] not in {"revoke", "revise"}
                            or setting_index is None
                            or update_index is None
                        ):
                            row = {**none_row, "condition": condition, "copied_from": "none_not_applicable"}
                        else:
                            links = [
                                {
                                    "old": s31_version._indices(_span(base, setting_index)),
                                    "new": s31_version._indices(_span(base, update_index)),
                                    "r": math.exp(4),
                                }
                            ]
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                base,
                                cache,
                                links,
                                eos,
                                args.max_new_tokens,
                                protected=True,
                            )
                            row = _base_row(item, condition, ids, reply, detected=True, detection_count=1)
                    elif condition == "VS-inf":
                        links = [
                            s24_replay._rule_link(rule, "b", 1.0, "cuda:0")
                            for rule in rules
                        ]
                        ids, reply = _run_link(
                            model,
                            tokenizer,
                            base,
                            cache,
                            eos,
                            links,
                            args.max_new_tokens,
                        )
                        row = _base_row(item, condition, ids, reply, detected=True, detection_count=len(entries))
                    elif condition == "InstABoost-auto":
                        bias = s29_methods._full_bias(base, rules, 15)
                        ids, reply = s29_methods._decode_full(
                            model,
                            tokenizer,
                            base,
                            bias,
                            eos,
                        )
                        row = _base_row(item, condition, ids, reply, detected=True, detection_count=len(entries))
                    else:
                        raise ValueError(f"unsupported HF condition: {condition}")
                    _write_row(path, row)
            finally:
                del cache, base
            if (item_index + 1) % 10 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "reset_s6b_hf",
                            "done": item_index + 1,
                            "total": len(items),
                            "rows": len(list(rows_dir.glob("*.json"))),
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
    with (args.out / "s6b_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(args.conditions),
        "structure": structure,
    }
    (args.out / "s6b_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--none-rows", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("none", "explicit", "v4-auto", "v4-given", "VS-inf", "InstABoost-auto"),
        required=True,
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
