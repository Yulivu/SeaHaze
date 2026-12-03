#!/usr/bin/env python3
"""Supplement 30 Section 1: expand the frozen CICM development grid."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s20_run, s29_local_runs, s29_methods
from scripts import s22_f_run as f

EXT_HEAD_COUNTS = (64, 128, 225)
EXT_MULTS = (4, 8)
ALL_POSITION_MULTS = (2, 4, 8)
HEADS_PER_LAYER = 24
GROUPS = ("keep", "hardneg", "revoke", "revise")


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _load_none(path: Path) -> list[dict]:
    return [
        json.loads(row.read_text(encoding="utf-8"))
        for row in sorted(path.glob("*.json"))
    ]


def _all_heads(full_layers):
    return {
        layer: set(range(HEADS_PER_LAYER))
        for layer in full_layers
    }


def _extended_rows(
    model,
    tokenizer,
    items,
    detections,
    none_rows,
    ranking,
    eos,
    full_layers,
    out: Path,
):
    none = {row["item_id"]: row for row in none_rows}
    rows = []
    names = [f"cicm-ext-all-m{multiplier}" for multiplier in ALL_POSITION_MULTS]
    for item_index, item in enumerate(items):
        entries = detections.get(item["item_id"], [])
        if not entries:
            for name in names:
                rows.append({**none[item["item_id"]], "condition": name})
            continue
        prepared = s29_methods._prepare(tokenizer, item)
        rules = s29_methods._rules(prepared, entries)
        pending = [
            multiplier
            for multiplier in ALL_POSITION_MULTS
            if not (
                out
                / "cicm_ext"
                / "rows"
                / f"{item_index:03d}_cicm-ext-all-m{multiplier}.json"
            ).exists()
        ]
        if not pending:
            for multiplier in ALL_POSITION_MULTS:
                path = (
                    out
                    / "cicm_ext"
                    / "rows"
                    / f"{item_index:03d}_cicm-ext-all-m{multiplier}.json"
                )
                rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        base_cache = s29_methods._build_normal_prefix_cache(
            model, prepared["prefix_ids"]
        )
        store = s29_methods._capture_logit_store(
            model,
            prepared,
            s29_methods._capture_spans(prepared, rules),
            prefix_cache=base_cache,
        )
        del base_cache
        for multiplier in ALL_POSITION_MULTS:
            name = f"cicm-ext-all-m{multiplier}"
            path = (
                out
                / "cicm_ext"
                / "rows"
                / f"{item_index:03d}_{name}.json"
            )
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            bias = s29_methods._cicm_bias(
                prepared=prepared,
                rules=rules,
                logit_store=store,
                multiplier=multiplier,
                selected_heads=_all_heads(full_layers),
                full_layers=full_layers,
            )
            ids, reply = s29_methods._decode_cicm(
                model,
                tokenizer,
                prepared,
                bias,
                eos,
                last_only=False,
            )
            row = {
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "group": item["group"],
                "condition": name,
                "checks": s20_run._checks(item, reply),
                "output_token_ids_private": ids,
                "reply_private": reply,
            }
            _save(path, row)
            rows.append(row)
        del store, prepared, rules
        if (item_index + 1) % 10 == 0 or item_index + 1 == len(items):
            print(
                json.dumps(
                    {
                        "phase": "S30_CICM_extended",
                        "completed": item_index + 1,
                        "total": len(items),
                    }
                ),
                flush=True,
            )
    return rows, names


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S30 development grid requires CUDA_VISIBLE_DEVICES=1")
    items, _heads = old._load_items(args)
    detections = s29_local_runs._load_detections(
        args.detections, args.auto_spans
    )
    none_rows = _load_none(args.none_rows)
    if len(none_rows) != len(items):
        raise ValueError("S30 development none rows do not cover the 294 items")
    old_metrics = json.loads(args.s29_metrics.read_text(encoding="utf-8"))
    ranking_payload = json.loads(args.head_selection.read_text(encoding="utf-8"))
    ranking = list(ranking_payload["ranking"])
    if len(ranking) != 225:
        raise ValueError(f"expected 225 positive heads, got {len(ranking)}")
    model, tokenizer, structure = f._load_runtime(args.model)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        saved_counts = s29_methods.CICM_HEAD_COUNTS, s29_methods.CICM_MULTS
        s29_methods.CICM_HEAD_COUNTS = EXT_HEAD_COUNTS
        s29_methods.CICM_MULTS = EXT_MULTS
        try:
            extension_rows, extension_conditions = (
                s29_methods._generate_cicm_conditions(
                    model,
                    tokenizer,
                    items,
                    detections,
                    none_rows,
                    ranking,
                    eos,
                    full_layers,
                    args.out,
                )
            )
        finally:
            s29_methods.CICM_HEAD_COUNTS, s29_methods.CICM_MULTS = saved_counts
        extended_rows, extended_conditions = _extended_rows(
            model,
            tokenizer,
            items,
            detections,
            none_rows,
            ranking,
            eos,
            full_layers,
            args.out,
        )
        original = {
            name: copy.deepcopy(counts)
            for name, counts in old_metrics["selection"]["settings"].items()
        }
        for head_count, multiplier, _heads in extension_conditions:
            name = s29_methods._condition_name(
                "cicm", head_count, multiplier
            )
            original[name] = s29_local_runs._summary(
                extension_rows,
                items,
                name,
                fallback_rows=none_rows,
            )
        original_complexity = {}
        for name in original:
            head_text, multiplier_text = name.rsplit("-", 2)[1:]
            if name.startswith("cicm-k"):
                original_complexity[name] = (
                    int(head_text[1:]),
                    int(multiplier_text[1:]),
                )
            else:
                raise ValueError(f"unexpected CICM original condition: {name}")
        original_selection = s29_methods._select(
            original,
            old_metrics["none"],
            original_complexity,
        )
        extended = {
            name: s29_local_runs._summary(
                extended_rows,
                items,
                name,
                fallback_rows=none_rows,
            )
            for name in extended_conditions
        }
        extended_selection = s29_methods._select(
            extended,
            old_metrics["none"],
            {
                name: (int(name.rsplit("m", 1)[1]),)
                for name in extended
            },
        )
        report = {
            "phase": "S30_CICM_grid",
            "none": old_metrics["none"],
            "original": original_selection,
            "extended": extended_selection,
            "metadata": {
                "code_commit": s20.code_commit(),
                "conditions": {
                    "original": list(original),
                    "extended": list(extended),
                },
                "physical_rows": {
                    "original_extension": len(extension_rows),
                    "extended": len(extended_rows),
                },
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        _save(args.out / "s30_cicm_grid_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s29_methods.s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--auto-spans", type=Path, required=True)
    parser.add_argument("--none-rows", type=Path, required=True)
    parser.add_argument("--s29-metrics", type=Path, required=True)
    parser.add_argument("--head-selection", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
