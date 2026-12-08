#!/usr/bin/env python3
"""S9 v4.1 multi-rule comparison on the Ji R=8 records."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core, s24_d, s27_recheck, s31_version, s33_common, s35_common, s35_multi
from scripts import s22_f_run as f

CONDITIONS = ("none", "VS-inf", "v4", "v4.1")
MAX_NEW = 48


def _decode_v41(model, tokenizer, cache, prepared, rules, eos):
    links = s31_version.substitution_links(
        rules,
        [math.exp(4) for _rule in rules],
    )
    mask = s31_version.user_mask_for_prepared(prepared, device="cuda:0")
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
        aggregate=True,
    )


def run(args) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S9 requires CUDA_VISIBLE_DEVICES=1")
    records = [row for row in s20.read_jsonl(args.data) if int(row["r_count"]) == 8]
    if len(records) != 67:
        raise ValueError(f"expected 67 R=8 records, got {len(records)}")
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(tokenizer)
    if overlap:
        raise RuntimeError("judge yes/no first-token classes overlap")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    query_index = 0
    try:
        for record in records:
            rules, keep = f._rule_models(record)
            for query_kind, query in f._queries(record):
                query_index += 1
                prepared = f._prepare(tokenizer, record, rules, "none", query, False)
                prepared_rules = s24_d._f_rules(prepared, record)
                cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                try:
                    for condition in CONDITIONS:
                        path = rows_dir / f"{query_index - 1:03d}_{condition}.json"
                        if path.exists():
                            continue
                        if condition == "none":
                            ids, reply = s35_multi._decode_plain(
                                model, tokenizer, cache, prepared, eos
                            )
                        elif condition == "VS-inf":
                            ids, reply, _attention = s35_multi._decode_version(
                                model, tokenizer, cache, prepared, prepared_rules, condition, eos
                            )
                        elif condition == "v4":
                            ids, reply, _attention = s35_multi._decode_version(
                                model, tokenizer, cache, prepared, prepared_rules, "VS-P", eos
                            )
                        elif condition == "v4.1":
                            ids, reply = _decode_v41(
                                model, tokenizer, cache, prepared, prepared_rules, eos
                            )
                        else:
                            raise ValueError(condition)
                        row = {
                            "item_id": f"S9|{record['base_id']}|{query_kind}",
                            "base_id": record["base_id"],
                            "group": record["group"],
                            "query_kind": query_kind,
                            "condition": condition,
                            "checks": f._checks(record, rules, keep, query_kind, reply),
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                            "quality": s35_common.quality_fields(
                                model,
                                tokenizer,
                                query,
                                ids,
                                reply,
                                eos,
                                yes_ids,
                                no_ids,
                            ),
                        }
                        s33_common.save_json(path, row)
                finally:
                    del cache, prepared, prepared_rules
                if query_index % 10 == 0 or query_index == 201:
                    print(
                        json.dumps(
                            {
                                "phase": "S9_v41",
                                "questions": query_index,
                                "total": 201,
                                "rows": len(list(rows_dir.glob("*.json"))),
                            }
                        ),
                        flush=True,
                    )
        rows = s35_common.merge_rows(
            rows_dir,
            args.out,
            expected=len(CONDITIONS) * 201,
        )
        table = {}
        for condition in CONDITIONS:
            selected = [row for row in rows if row["condition"] == condition]
            target = [
                row
                for row in selected
                if row["query_kind"].startswith("target")
                and row["group"] in {"revoke", "revise"}
            ]
            keep_rows = [row for row in selected if row["query_kind"] == "keep"]
            table[condition] = {
                "changed_correct": sum(
                    bool(row["checks"]["target_correct"]) for row in target
                ),
                "changed_n": len(target),
                "keep_correct": sum(
                    bool(row["checks"]["keep_correct"]) for row in keep_rows
                ),
                "keep_n": len(keep_rows),
            }
        p = {
            condition: s35_common.quality_summary(rows, condition)
            for condition in CONDITIONS
        }
        report = {
            "phase": "S9_v41",
            "questions": 201,
            "conditions": list(CONDITIONS),
            "table": table,
            "quality": p,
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
        (args.out / "s9_v41_metrics.json").write_text(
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
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
