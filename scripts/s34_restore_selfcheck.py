#!/usr/bin/env python3
"""Supplement 34 recovery self-check for frozen v4 generation."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import (
    s21_core,
    s29_methods,
    s30_final,
    s31_select,
    s31_version,
    s33_common,
)
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto

MAX_NEW = 48
SEED = 20261204
PER_GROUP = 5
GROUPS = ("keep", "hardneg", "revoke", "revise")


def _selected_items(items):
    rng = random.Random(SEED)
    selected = []
    for group in GROUPS:
        candidates = sorted(
            (item for item in items if item["group"] == group),
            key=lambda item: item["item_id"],
        )
        if len(candidates) < PER_GROUP:
            raise ValueError(f"not enough {group} items for self-check")
        selected.extend(rng.sample(candidates, PER_GROUP))
    return selected


def _stored_rows(path: Path):
    output = {}
    for row_path in sorted(path.glob("*.json")):
        row = json.loads(row_path.read_text(encoding="utf-8"))
        output[(row["item_id"], row["condition"])] = row
    return output


def _comparison_rows(rows, stored_none, stored_vsp):
    stored = {}
    for (item_id, condition), row in stored_none.items():
        if condition == "none":
            stored[(item_id, "none")] = row
    for (item_id, condition), row in stored_vsp.items():
        if condition == "VS-P":
            stored[(item_id, "VS-P")] = row
    comparison = {}
    for condition in ("none", "VS-P"):
        condition_rows = [row for row in rows if row["condition"] == condition]
        matches = sum(
            row["checks"] == stored[(row["item_id"], condition)]["checks"]
            for row in condition_rows
        )
        comparison[condition] = {
            "matched": matches,
            "total": len(condition_rows),
            "proportion": matches / len(condition_rows),
        }
    return comparison


def _report(
    selected,
    rows,
    stored_none,
    stored_vsp,
    args,
    elapsed,
    structure,
    summarized_existing,
):
    comparison = _comparison_rows(rows, stored_none, stored_vsp)
    total_matches = sum(value["matched"] for value in comparison.values())
    return {
        "phase": "S34_restore_selfcheck",
        "seed": SEED,
        "per_group": PER_GROUP,
        "selected_items": len(selected),
        "rows": len(rows),
        "group_counts": {
            group: sum(item["group"] == group for item in selected)
            for group in GROUPS
        },
        "comparison": comparison,
        "overall": {
            "matched": total_matches,
            "total": len(rows),
            "proportion": total_matches / len(rows),
        },
        "metadata": {
            "code_commit": args.code_commit,
            "model": str(args.model),
            "gpu": "GPU1",
            "batch_size": 1,
            "greedy": True,
            "dtype": "bfloat16",
            "max_new_tokens": MAX_NEW,
            "elapsed_seconds": elapsed,
            "structure": structure,
            "processes": 1,
            "summarized_existing_rows": bool(summarized_existing),
        },
    }


def _plain(model, tokenizer, base, cache, eos):
    ids, reply = s30_final._run_link(
        model, tokenizer, base, cache, eos, None, []
    )
    return ids, reply


def _save(path: Path, row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    s33_common.save_json(path, row)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S34 self-check requires CUDA_VISIBLE_DEVICES=1")
    items = s31_select._load_items(args.items)
    selected = _selected_items(items)
    profiles = {
        item["item_id"]: json.loads(
            (args.profiles / f"{item['item_id'].replace('|', '_')}.json").read_text(
                encoding="utf-8"
            )
        )
        for item in items
    }
    scores = s31_select._scores(args.scores)
    detections, score_by_key, rank_by_key = s31_select._detections(
        items, profiles, scores, args.out
    )
    spans = json.loads(args.spans.read_text(encoding="utf-8"))
    stored_none = _stored_rows(args.stored_none)
    stored_vsp = _stored_rows(args.stored_vsp)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    existing = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(rows_dir.glob("*.json"))
    ]
    if args.summarize_only or len(existing) == len(selected) * 2:
        if len(existing) != len(selected) * 2:
            raise ValueError(
                f"expected {len(selected) * 2} existing rows, got {len(existing)}"
            )
        report = _report(
            selected,
            existing,
            stored_none,
            stored_vsp,
            args,
            time.monotonic() - started,
            None,
            True,
        )
        s33_common.save_json(args.out / "s34_restore_selfcheck.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0

    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    try:
        for index, item in enumerate(selected, start=1):
            entries = s31_select._entries(
                detections,
                spans,
                score_by_key,
                rank_by_key,
                item["item_id"],
            )
            base = s31_select.s20_final_prepare(tokenizer, item)
            cache = s29_methods._build_normal_prefix_cache(
                model, base["prefix_ids"]
            )
            try:
                ids, reply = _plain(model, tokenizer, base, cache, eos)
                rows = {
                    "none": s30_final._row(item, "none", ids, reply),
                }
                if entries:
                    rules = auto._rules(base, entries)
                    links = s31_version.substitution_links(
                        rules, [math.exp(4) for _rule in rules]
                    )
                    user_mask = s31_version.user_mask_for_prepared(
                        base, device="cuda:0"
                    )
                    ids_p, reply_p = s31_version.generate_with_version(
                        model,
                        tokenizer,
                        cache,
                        base,
                        links,
                        g=16,
                        max_new=MAX_NEW,
                        eos=eos,
                        user_mask=user_mask,
                        record_user_mask=user_mask,
                    )
                    rows["VS-P"] = s30_final._row(
                        item, "VS-P", ids_p, reply_p
                    )
                else:
                    rows["VS-P"] = s30_final._fallback(rows["none"], "VS-P")
                for condition, row in rows.items():
                    row["detected"] = bool(entries)
                    row["detection_count"] = len(entries)
                    _save(
                        rows_dir / f"{index - 1:03d}_{auto._safe(condition)}.json",
                        row,
                    )
            finally:
                del cache, base
            if index % 5 == 0:
                print(
                    json.dumps(
                        {
                            "phase": "S34_restore_selfcheck",
                            "completed": index,
                            "total": len(selected),
                        }
                    ),
                    flush=True,
                )

        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        if len(rows) != len(selected) * 2:
            raise ValueError(f"expected 40 self-check rows, got {len(rows)}")
        report = _report(
            selected,
            rows,
            stored_none,
            stored_vsp,
            args,
            time.monotonic() - started,
            structure,
            False,
        )
        s33_common.save_json(args.out / "s34_restore_selfcheck.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--stored-none", type=Path, required=True)
    parser.add_argument("--stored-vsp", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
