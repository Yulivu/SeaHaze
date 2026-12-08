#!/usr/bin/env python3
"""S9 v4/v4.1 comparison on development set two."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import (
    s21_core,
    s27_recheck,
    s29_methods,
    s30_final,
    s31_select,
    s31_version,
    s35_common,
    s35_dev2,
)
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto

CONDITIONS = ("v4", "v4.1")
GROUPS = ("keep", "hardneg", "revoke", "revise")
MAX_NEW = 48


def _decode(model, tokenizer, cache, prepared, links, mask, eos, aggregate):
    return s31_version.generate_with_version(
        model,
        tokenizer,
        cache,
        prepared,
        links,
        g=16,
        max_new=MAX_NEW,
        eos=eos,
        user_mask=mask,
        record_user_mask=mask,
        aggregate=aggregate,
    )


def run(args) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S9 dev2 requires CUDA_VISIBLE_DEVICES=1")
    items = s31_select._load_items(args.items)
    if len(items) != 450:
        raise ValueError(f"expected 450 dev2 items, got {len(items)}")
    if args.limit_items is not None:
        items = items[: args.limit_items]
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
    none_rows, none_by_item = s35_dev2._none_rows(args.none_rows)
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(tokenizer)
    if overlap:
        raise RuntimeError("judge yes/no first-token classes overlap")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for index, item in enumerate(items, start=1):
            entries = s31_select._entries(
                detections,
                spans,
                score_by_key,
                rank_by_key,
                item["item_id"],
            )
            if entries:
                base = s31_select.s20_final_prepare(tokenizer, item)
                cache = s29_methods._build_normal_prefix_cache(model, base["prefix_ids"])
                rules = auto._rules(base, entries)
                mask = s31_version.user_mask_for_prepared(base, device="cuda:0")
                links = s31_version.substitution_links(
                    rules,
                    [math.exp(4) for _rule in rules],
                )
            else:
                base = cache = rules = mask = links = None
            try:
                for condition in CONDITIONS:
                    path = rows_dir / f"{index - 1:03d}_{condition}.json"
                    if path.exists():
                        continue
                    if not entries:
                        row = {
                            **copy.deepcopy(s30_final._fallback(
                                none_by_item[item["item_id"]],
                                condition,
                            )),
                            "detected": False,
                            "detection_count": 0,
                            "copied_from": "none",
                        }
                    else:
                        ids, reply = _decode(
                            model,
                            tokenizer,
                            cache,
                            base,
                            links,
                            mask,
                            eos,
                            condition == "v4.1",
                        )
                        row = s30_final._row(item, condition, ids, reply)
                        row.update(
                            {
                                "detected": True,
                                "detection_count": len(entries),
                                "copied_from": None,
                                "quality": s35_common.quality_fields(
                                    model,
                                    tokenizer,
                                    str(item["messages"][-1]["content"]),
                                    ids,
                                    reply,
                                    eos,
                                    yes_ids,
                                    no_ids,
                                ),
                            }
                        )
                    s31_select._save(path, row)
            finally:
                del cache, base, rules, mask, links
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S9_v41_dev2",
                            "items": index,
                            "total": len(items),
                            "rows": len(list(rows_dir.glob("*.json"))),
                        }
                    ),
                    flush=True,
                )
        rows = s35_common.merge_rows(
            rows_dir,
            args.out,
            expected=len(items) * len(CONDITIONS),
        )
        table = {
            condition: s35_dev2._summary(rows, items, condition, none_rows)
            for condition in CONDITIONS
        }
        table["none"] = s35_dev2._summary(none_rows, items, "none", none_rows)
        keyed = {(row["item_id"], row["condition"]): row for row in rows}
        pair = s35_common.paired_all(keyed, "v4.1", "v4")
        target_total = int(table["v4.1"]["target_total"])
        target_n = int(
            table["v4.1"]["revoke"]["n"] + table["v4.1"]["revise"]["n"]
        )
        target_ok = target_total >= 174 and target_n == 228
        report = {
            "phase": "S9_v41_dev2",
            "items": len(items),
            "table": table,
            "v4_1_minus_v4": pair,
            "target_gate_pass": bool(target_ok),
            "target_total": target_total,
            "target_n": target_n,
            "metadata": {
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "greedy": True,
                "dtype": "bfloat16",
                "max_new_tokens": MAX_NEW,
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
            },
        }
        (args.out / "s9_v41_dev2_metrics.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2))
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
    parser.add_argument("--none-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-items", type=int)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
