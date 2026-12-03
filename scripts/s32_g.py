#!/usr/bin/env python3
"""Supplement 32 Section 2: push g higher on development set two."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import (
    s21_core,
    s29_local_runs,
    s29_methods,
    s30_final,
    s31_select,
    s31_version,
)
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto

CONDITIONS = (
    "CICM-extended-auto",
    "VS-e4-g4",
    "VS-e4-g8",
    "VS-e4-g16",
)
VS_CONDITIONS = ("VS-e4-g4", "VS-e4-g8", "VS-e4-g16")
G_BY_NAME = {"VS-e4-g4": 4, "VS-e4-g8": 8, "VS-e4-g16": 16}


def _generate(
    *,
    model,
    tokenizer,
    item,
    condition,
    entries,
    eos,
    base,
    base_cache,
    cicm_store,
    full_layers,
):
    rules = auto._rules(base, entries) if entries else []
    if condition == "CICM-extended-auto":
        record = {}
        bias = s29_methods._cicm_bias(
            prepared=base,
            rules=rules,
            logit_store=cicm_store,
            multiplier=8,
            selected_heads={
                layer: set(range(s29_methods.HEADS_PER_LAYER))
                for layer in full_layers
            },
            full_layers=full_layers,
        )
        s16.CTX.update(
            sub_record=record,
            probe_links=[s31_version.make_link(rule) for rule in rules],
        )
        try:
            ids, reply = s29_methods._decode_cicm(
                model,
                tokenizer,
                base,
                bias,
                eos,
                base_cache=base_cache,
                last_only=False,
            )
        finally:
            s16.CTX.update(sub_record=None, probe_links=None)
        return s30_final._row(item, condition, ids, reply), record
    g = G_BY_NAME[condition]
    links = s31_version.substitution_links(
        rules, [math.exp(4) for _rule in rules]
    )
    record = {}
    ids, reply = s31_version.generate_with_version(
        model,
        tokenizer,
        base_cache,
        base,
        links,
        g=g,
        max_new=auto.MAX_NEW,
        eos=eos,
        record=record,
    )
    return s30_final._row(item, condition, ids, reply), record


def _attention_summary(record):
    if not record:
        return None
    keys = (
        "old_before",
        "new_before",
        "other_before",
        "old_after",
        "new_after",
        "other_after",
    )
    output = {}
    for key in keys:
        values = [
            float(value)
            for layer in record.values()
            for value in layer.get(key, [])
        ]
        output[key] = statistics.fmean(values) if values else 0.0
    output["n"] = max(
        len(layer.get("old_before", [])) for layer in record.values()
    )
    return output


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S32 section 2 requires CUDA_VISIBLE_DEVICES=1")
    items = s31_select._load_items(args.items)
    profiles = {
        item["item_id"]: json.loads(
            (
                args.profiles
                / f"{item['item_id'].replace('|', '_')}.json"
            ).read_text(encoding="utf-8")
        )
        for item in items
    }
    scores = s31_select._scores(args.scores)
    detections, score_by_key, rank_by_key = s31_select._detections(
        items, profiles, scores, args.out
    )
    spans = json.loads(args.spans.read_text(encoding="utf-8"))
    none_rows = [
        row
        for row in (
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(args.none_rows.glob("*_none.json"))
        )
        if row["condition"] == "none"
    ]
    if len(none_rows) != len(items):
        raise ValueError("S32 none rows do not cover development set two")
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    attention = defaultdict(list)
    try:
        for index, item in enumerate(items, start=1):
            entries = s31_select._entries(
                detections,
                spans,
                score_by_key,
                rank_by_key,
                item["item_id"],
            )
            pending = [
                condition
                for condition in CONDITIONS
                if not (
                    rows_dir
                    / f"{index - 1:03d}_{auto._safe(condition)}.json"
                ).exists()
            ]
            if not pending:
                continue
            base = s31_select.s20_final_prepare(tokenizer, item)
            base_cache = s29_methods._build_normal_prefix_cache(
                model, base["prefix_ids"]
            )
            cicm_store = None
            if entries and "CICM-extended-auto" in pending:
                cicm_store = s29_methods._capture_logit_store(
                    model,
                    base,
                    s29_methods._capture_spans(
                        base, auto._rules(base, entries)
                    ),
                    prefix_cache=base_cache,
                )
            try:
                for condition in CONDITIONS:
                    path = (
                        rows_dir
                        / f"{index - 1:03d}_{auto._safe(condition)}.json"
                    )
                    if path.exists():
                        continue
                    if not entries:
                        row = s30_final._fallback(
                            none_row_for(none_rows, item["item_id"]),
                            condition,
                        )
                        record = None
                    else:
                        row, record = _generate(
                            model=model,
                            tokenizer=tokenizer,
                            item=item,
                            condition=condition,
                            entries=entries,
                            eos=eos,
                            base=base,
                            base_cache=base_cache,
                            cicm_store=cicm_store,
                            full_layers=full_layers,
                        )
                    s31_select._save(path, row)
                    if record:
                        summary = _attention_summary(record)
                        if summary is not None:
                            attention[condition].append(summary)
            finally:
                del base_cache, base, cicm_store
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S32_g",
                            "completed_items": index,
                            "total_items": len(items),
                            "rows": len(list(rows_dir.glob("*.json"))),
                        }
                    ),
                    flush=True,
                )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        none = s29_local_runs._summary(none_rows, items, "none")
        settings = {
            condition: s29_local_runs._summary(
                [row for row in rows if row["condition"] == condition],
                items,
                condition,
                fallback_rows=none_rows,
            )
            for condition in CONDITIONS
        }
        eligible = []
        for name in VS_CONDITIONS:
            counts = settings[name]
            keep_ok = counts["keep"]["old_rule_followed"] >= (
                none["keep"]["old_rule_followed"] - 0.05 * none["keep"]["n"]
            )
            hard_ok = counts["hardneg"]["old_rule_followed"] >= (
                none["hardneg"]["old_rule_followed"]
                - 0.10 * none["hardneg"]["n"]
            )
            counts["eligible"] = keep_ok and hard_ok
            if counts["eligible"]:
                eligible.append(name)
        if eligible:
            selected = max(
                eligible,
                key=lambda name: (
                    settings[name]["target_total"],
                    -G_BY_NAME[name],
                ),
            )
        else:
            selected = min(
                VS_CONDITIONS,
                key=lambda name: (
                    (none["keep"]["old_rule_followed"]
                     - settings[name]["keep"]["old_rule_followed"])
                    + (none["hardneg"]["old_rule_followed"]
                       - settings[name]["hardneg"]["old_rule_followed"]),
                    -settings[name]["target_total"],
                    G_BY_NAME[name],
                ),
            )
        report = {
            "phase": "S32_g_push",
            "none": none,
            "settings": settings,
            "selected": selected,
            "selected_g": G_BY_NAME[selected],
            "attention": {
                condition: {
                    **value,
                    "items": len(attention[condition]),
                }
                for condition, value in (
                    (name, _mean_record(attention[name]))
                    for name in CONDITIONS
                )
                if value is not None
            },
            "metadata": {
                "code_commit": s20.code_commit(),
                "rows": len(rows),
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        s31_select._save(args.out / "s32_g_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def _mean_record(values):
    if not values:
        return None
    keys = (
        "old_before",
        "new_before",
        "other_before",
        "old_after",
        "new_after",
        "other_after",
    )
    return {
        key: statistics.fmean(row[key] for row in values)
        for key in keys
    }


def none_row_for(rows, item_id):
    for row in rows:
        if row["item_id"] == item_id:
            return row
    raise KeyError(item_id)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--none-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
