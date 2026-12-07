#!/usr/bin/env python3
"""Run the frozen CICM original/extended S6b conditions."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s22_f_run, s26_auto38, s29_methods

CONDITIONS = ("none", "CICM-original-auto", "CICM-extended-auto")
MAX_NEW = 48


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_row(path: Path, row: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _prepare(tokenizer, item):
    return s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )


def _none(model, tokenizer, prepared, cache, eos):
    ids, _first, _record = s22_f_run.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _row(item, condition, ids, reply, entries, copied_from=None):
    return {
        "item_id": item["item_id"],
        "base_id": item.get("base_id"),
        "condition": condition,
        "output_token_ids_private": ids,
        "reply_private": reply,
        "detected": bool(entries),
        "detection_count": len(entries),
        "copied_from": copied_from,
    }


def _selected_original(ranking: list[dict], count: int):
    selected = {}
    for row in ranking[:count]:
        selected.setdefault(int(row["layer"]), set()).add(int(row["head"]))
    return selected


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S6b CICM requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    ranking = json.loads(args.head_ranking.read_text(encoding="utf-8"))["ranking"]
    original_heads = _selected_original(ranking, args.original_heads)
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    extended_heads = {
        layer: set(range(s29_methods.HEADS_PER_LAYER))
        for layer in full_layers
    }
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for index, item in enumerate(items, start=1):
            entries = detections.get(item["item_id"], [])
            prepared = _prepare(tokenizer, item)
            cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
            try:
                none_path = rows_dir / f"{index - 1:03d}_none.json"
                if none_path.exists():
                    none_row = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _none(model, tokenizer, prepared, cache, eos)
                    none_row = _row(item, "none", ids, reply, [])
                    _write_row(none_path, none_row)
                if not entries:
                    for condition in CONDITIONS[1:]:
                        path = rows_dir / f"{index - 1:03d}_{condition}.json"
                        if not path.exists():
                            _write_row(
                                path,
                                {
                                    **none_row,
                                    "condition": condition,
                                    "copied_from": "none",
                                },
                            )
                    continue
                rules = s26_auto38._rules(prepared, entries)
                spans = s29_methods._capture_spans(prepared, rules)
                logit_store = s29_methods._capture_logit_store(
                    model,
                    prepared,
                    spans,
                    prefix_cache=cache,
                )
                for condition, selected, multiplier, last_only in (
                    ("CICM-original-auto", original_heads, args.original_multiplier, True),
                    ("CICM-extended-auto", extended_heads, args.extended_multiplier, False),
                ):
                    path = rows_dir / f"{index - 1:03d}_{condition}.json"
                    if path.exists():
                        continue
                    bias = s29_methods._cicm_bias(
                        prepared=prepared,
                        rules=rules,
                        logit_store=logit_store,
                        multiplier=multiplier,
                        selected_heads=selected,
                        full_layers=full_layers,
                    )
                    ids, reply = s29_methods._decode_cicm(
                        model,
                        tokenizer,
                        prepared,
                        bias,
                        eos,
                        base_cache=cache,
                        last_only=last_only,
                    )
                    _write_row(
                        path,
                        _row(item, condition, ids, reply, entries),
                    )
            finally:
                del cache, prepared
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "reset_s6b_cicm",
                            "done": index,
                            "total": len(items),
                            "rows": len(list(rows_dir.glob("*.json"))),
                        }
                    ),
                    flush=True,
                )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(rows_dir.glob("*.json"))]
    with (args.out / "s6b_cicm_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(CONDITIONS),
        "original_heads": args.original_heads,
        "original_multiplier": args.original_multiplier,
        "extended_multiplier": args.extended_multiplier,
        "elapsed_seconds": time.monotonic() - started,
        "structure": structure,
    }
    (args.out / "s6b_cicm_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--head-ranking", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original-heads", type=int, default=128)
    parser.add_argument("--original-multiplier", type=float, default=8)
    parser.add_argument("--extended-multiplier", type=float, default=8)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
