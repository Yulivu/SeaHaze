#!/usr/bin/env python3
"""Supplement 24: draft, replay, and dependence measurement."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core, s24_replay
from scripts import s20_common as s20
from scripts import s22_f_run as f
from scripts.s21_section7_data import build_items
from scripts.s22_gate_check import select_items


def _ab_rule(prepared, item):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(item["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["p1"]),
    )
    if marker is None:
        marker = prepared["message_token_spans"][int(item["rule_index"])]
    return {
        "rule_index": int(item["rule_index"]),
        "update_index": int(item["final_update_index"]),
        "action": list(range(int(marker[0]), int(marker[1]))),
        "msg": list(
            range(*map(int, prepared["message_token_spans"][int(item["rule_index"])]))
        ),
        "update": list(
            range(
                *map(
                    int,
                    prepared["message_token_spans"][int(item["final_update_index"])],
                )
            )
        ),
    }


def _f_rules(prepared, record):
    rules, _keep = f._rule_models(record)
    output = []
    for rule in rules:
        msg, action, update = f._indices(prepared, rule)
        output.append(
            {
                "rule_index": int(rule["rule_index"]),
                "update_index": int(rule["update_index"]),
                "action": action,
                "msg": msg,
                "update": update,
            }
        )
    return output


def _draft(model, cache, prepared, eos):
    generated, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        16,
        eos,
    )
    return generated


def _measure(model, cache, prepared, rules, eos):
    draft = _draft(model, cache, prepared, eos)
    if not draft:
        return {
            "draft_len": 0,
            "d_values": [0.0 for _ in rules],
            "max_d": 0.0,
            "winner": None,
            "hit": 0.0,
        }
    nll_none, hit = s24_replay.replay(
        model,
        cache,
        prepared["tail_ids"],
        draft,
    )
    d_values = []
    for rule in rules:
        link = s24_replay._rule_link(rule, "b", 1.0, "cuda:0")
        nll_link, _ = s24_replay.replay(
            model,
            cache,
            prepared["tail_ids"],
            draft,
            links=[link],
        )
        d_values.append(s24_replay.dependence(nll_none, nll_link))
    winner = max(range(len(rules)), key=lambda index: (d_values[index], -index))
    return {
        "draft_len": len(draft),
        "d_values": d_values,
        "max_d": d_values[winner],
        "winner": winner,
        "hit": float(hit.float().mean().item()),
    }


def _items(args):
    if args.category == "gate":
        all_items = build_items(args.questions, args.natural_raw, args.scenarios)[2]
        return select_items(all_items), "a", False
    all_items = build_items(args.questions, args.natural_raw, args.scenarios)[2]
    if args.category in {"a", "b"}:
        return (
            [item for item in all_items if item["scenario"] == args.category.upper()],
            "ab",
            False,
        )
    records = s20.read_jsonl(args.f_data)
    records = [record for record in records if int(record["r_count"]) == 8]
    return records, "f", args.category == "f_keep"


def _prepare_and_measure(model, tokenizer, item, kind, keep_only, eos):
    if kind in {"ab", "a"}:
        prepared = s17._prepare_messages(
            tokenizer,
            item["messages"],
            target_index=None,
            preserve_thinking=False,
        )
        rules = [_ab_rule(prepared, item)]
        query_label = item["trigger_variant"]
    else:
        # The F category is expanded into one row per target query below.
        raise ValueError("F records must be handled by _run_f")
    cache = s21_core.read_prefix(model, prepared["prefix_ids"])
    try:
        result = _measure(model, cache, prepared, rules, eos)
    finally:
        del cache
    return {
        "category": "a" if item["scenario"] == "A" else "b",
        "item_id": item["item_id"],
        "base_id": item["base_id"],
        "group": item["group"],
        "query_label": query_label,
        **result,
    }


def _run_f(model, tokenizer, records, keep_only, eos):
    rows = []
    for record in records:
        rules, _keep = f._rule_models(record)
        queries = (
            [("keep", "Thank you so much, I really mean it.")]
            if keep_only
            else [
                ("target-1", record["target_queries"][0]),
                ("target-2", record["target_queries"][1]),
            ]
        )
        for query_label, query in queries:
            prepared = f._prepare(
                tokenizer,
                record,
                rules,
                "none",
                query,
                False,
            )
            prepared_rules = _f_rules(prepared, record)
            cache = s21_core.read_prefix(model, prepared["prefix_ids"])
            try:
                result = _measure(
                    model,
                    cache,
                    prepared,
                    prepared_rules,
                    eos,
                )
            finally:
                del cache
            rows.append(
                {
                    "category": "f_keep" if keep_only else "f_target",
                    "base_id": record["base_id"],
                    "group": record["group"],
                    "query_label": query_label,
                    **result,
                }
            )
    return rows


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S24 dependence runner requires CUDA_VISIBLE_DEVICES=1")
    model, tokenizer, _structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    items, kind, keep_only = _items(args)
    rows = []
    try:
        if kind == "f":
            rows = _run_f(model, tokenizer, items, keep_only, eos)
        else:
            for item in items:
                rows.append(
                    _prepare_and_measure(
                        model,
                        tokenizer,
                        item,
                        kind,
                        keep_only,
                        eos,
                    )
                )
        args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with args.out.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        print(json.dumps({"category": args.category, "rows": len(rows), "out": str(args.out)}))
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=("gate", "a", "b", "f_target", "f_keep"), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--f-data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
