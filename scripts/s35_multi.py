#!/usr/bin/env python3
"""Supplement 35 block one: Ji R=8 with VS-P in one run."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import (
    s21_core,
    s24_d,
    s27_recheck,
    s31_version,
    s33_common,
    s35_common,
)
from scripts import s22_f_run as f

MAX_NEW = 48
CONDITIONS = ("none", "VS-inf", "OURS-v3", "VS-P")


def _capture_plain_attention(model, prepared, rules, cache):
    import torch

    old = sorted({int(value) for rule in rules for value in rule["action"]})
    new = sorted({int(value) for rule in rules for value in rule["update"]})
    if set(old) & set(new):
        raise ValueError("old and new attention spans overlap")
    user_mask = s31_version.user_mask_for_prepared(prepared)
    user_extra = user_mask.clone()
    user_extra[old] = False
    user_extra[new] = False
    assigned = [(index, index + 1) for index in sorted(set(old) | set(new))]
    user_spans = [(index, index + 1) for index in user_extra.nonzero().flatten().tolist()]
    rest = s16._complement_spans(
        len(prepared["full_ids"]), assigned + user_spans
    )
    spans = {
        "old": [(index, index + 1) for index in old],
        "new": [(index, index + 1) for index in new],
        "user": user_spans,
        "rest": rest,
    }
    s16.CTX.update(
        capture=True,
        capture_query_span=None,
        spans=spans,
        store={},
        bias=None,
        head_bias=None,
        sub_links=None,
        sub_user_mask=None,
        sub_record_user_mask=None,
        probe_links=None,
    )
    try:
        with torch.no_grad():
            model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=copy.deepcopy(cache),
                use_cache=False,
            )
        sums = torch.zeros(4, dtype=torch.float64)
        count = 0
        for value in s16.CTX["store"].values():
            sums += value[:, -1, :].double().sum(dim=0)
            count += value.shape[0]
        means = (sums / max(1, count)).tolist()
    finally:
        s16.CTX.update(
            capture=False,
            capture_query_span=None,
            spans=None,
            store=None,
        )
    result = {}
    for index, name in enumerate(("old", "new", "user", "rest")):
        result[f"{name}_before"] = float(means[index])
        result[f"{name}_after"] = float(means[index])
    return result


def _decode_plain(model, tokenizer, cache, prepared, eos):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _decode_version(
    model,
    tokenizer,
    cache,
    prepared,
    rules,
    condition,
    eos,
):
    if condition == "VS-inf":
        ratio, g = math.inf, 1
    elif condition == "OURS-v3":
        ratio, g = math.exp(4), 16
    elif condition == "VS-P":
        ratio, g = math.exp(4), 16
    else:
        raise ValueError(condition)
    links = s31_version.substitution_links(
        rules, [ratio for _rule in rules]
    )
    record_mask = s31_version.user_mask_for_prepared(
        prepared, device="cuda:0"
    )
    algorithm_mask = record_mask if condition == "VS-P" else None
    record = {}
    ids, reply = s31_version.generate_with_version(
        model,
        tokenizer,
        cache,
        prepared,
        links,
        g=g,
        max_new=MAX_NEW,
        eos=eos,
        record=record,
        user_mask=algorithm_mask,
        record_user_mask=record_mask,
    )
    return ids, reply, s35_common.attention_summary(record)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S35 multi-rule run requires CUDA_VISIBLE_DEVICES=1")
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
                prepared = f._prepare(
                    tokenizer, record, rules, "none", query, False
                )
                prepared_rules = s24_d._f_rules(prepared, record)
                cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                try:
                    for condition in CONDITIONS:
                        path = rows_dir / f"{query_index - 1:03d}_{condition}.json"
                        if path.exists():
                            continue
                        if condition == "none":
                            ids, reply = _decode_plain(
                                model, tokenizer, cache, prepared, eos
                            )
                            attention = _capture_plain_attention(
                                model, prepared, prepared_rules, cache
                            )
                        else:
                            ids, reply, attention = _decode_version(
                                model,
                                tokenizer,
                                cache,
                                prepared,
                                prepared_rules,
                                condition,
                                eos,
                            )
                        row = {
                            "item_id": f"F35|{record['base_id']}|{query_kind}",
                            "base_id": record["base_id"],
                            "group": record["group"],
                            "query_kind": query_kind,
                            "condition": condition,
                            "checks": f._checks(
                                record, prepared_rules, keep, query_kind, reply
                            ),
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                            "attention": attention,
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
                                "phase": "S35_multi",
                                "completed_questions": query_index,
                                "total_questions": 201,
                                "physical_rows": len(list(rows_dir.glob("*.json"))),
                            }
                        ),
                        flush=True,
                    )
        rows = s35_common.merge_rows(
            rows_dir, args.out, expected=201 * len(CONDITIONS)
        )
        table = {}
        for condition in CONDITIONS:
            selected = [row for row in rows if row["condition"] == condition]
            revise = [
                row
                for row in selected
                if row["group"] == "revise" and row["query_kind"].startswith("target")
            ]
            revoke = [
                row
                for row in selected
                if row["group"] == "revoke" and row["query_kind"].startswith("target")
            ]
            keep_rows = [row for row in selected if row["query_kind"] == "keep"]
            table[condition] = {
                "revise_correct": sum(
                    bool(row["checks"]["target_correct"]) for row in revise
                ),
                "revise_n": len(revise),
                "revoke_correct": sum(
                    bool(row["checks"]["target_correct"]) for row in revoke
                ),
                "revoke_n": len(revoke),
                "keep_correct": sum(
                    bool(row["checks"]["keep_correct"]) for row in keep_rows
                ),
                "keep_n": len(keep_rows),
            }
            table[condition]["changed_correct"] = (
                table[condition]["revise_correct"]
                + table[condition]["revoke_correct"]
            )
        keyed = {(row["item_id"], row["condition"]): row for row in rows}
        pairs = {
            "VS-P-OURS-v3": s35_common.paired_all(
                keyed, "VS-P", "OURS-v3"
            ),
            "VS-P-VS-inf": s35_common.paired_all(
                keyed, "VS-P", "VS-inf"
            ),
        }
        none = table["none"]
        vs_inf = table["VS-inf"]
        vsp = table["VS-P"]
        keep_ok = vsp["keep_correct"] >= (
            none["keep_correct"] - 0.05 * none["keep_n"]
        )
        changed_ok = vsp["changed_correct"] >= vs_inf["changed_correct"]
        attention = defaultdict(list)
        for row in rows:
            if row.get("attention"):
                attention[row["condition"]].append(row["attention"])
        report = {
            "phase": "S35_multi_rule",
            "questions": 201,
            "physical_rows": len(rows),
            "conditions": list(CONDITIONS),
            "table": table,
            "pairs": pairs,
            "attention": {
                condition: s35_common.mean_attention(values)
                for condition, values in attention.items()
            },
            "quality": {
                condition: s35_common.quality_summary(rows, condition)
                for condition in CONDITIONS
            },
            "P1": {
                "keep_ok": bool(keep_ok),
                "changed_ok": bool(changed_ok),
                "pass": bool(keep_ok and changed_ok),
            },
            "metadata": {
                "code_commit": args.code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "greedy": True,
                "dtype": "bfloat16",
                "max_new_tokens": MAX_NEW,
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        s33_common.save_json(args.out / "s35_multi_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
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
    parser.add_argument("--code-commit", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
