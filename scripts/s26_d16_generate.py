#!/usr/bin/env python3
"""Supplement 26 D16 new-condition generation."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s21_core, s24_d, s24_replay
from scripts import s21_section7_data as section7
from scripts import s22_a_screen as a
from scripts import s22_e_screen as e
from scripts import s22_f_run as f
from scripts.s26_d16_core import VARIANTS, variant_links

MAX_NEW = 48
CONDITIONS = ("none", "b1", *VARIANTS, "remind-all")


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _links(rules, variant=None, device="cuda:0"):
    if variant in {None, "none", "remind-all"}:
        return []
    if variant == "b1":
        return [s24_replay._rule_link(rule, "b", 1.0, device) for rule in rules]
    raise ValueError("use variant_links for D16 variants")


def _descriptor(rules, d_values, condition, theta2):
    if condition == "none":
        return ("none",)
    if condition == "b1":
        return ("b1",)
    if condition == "remind-all":
        return ("remind",)
    theta = 0.4067939519882202 if condition in {"D16", "D16n"} else theta2
    winner = max(range(len(d_values)), key=lambda index: (float(d_values[index]), -index))
    if float(d_values[winner]) <= theta:
        return ("none" if "n" in condition.replace("-low", "") else "b1",)
    modes = []
    for index in range(len(rules)):
        modes.append("L16" if index == winner else ("b1" if "n" not in condition.replace("-low", "") else "none"))
    return tuple(modes)


def _direct_descriptor(condition):
    if condition == "none":
        return ("none",)
    if condition == "b1":
        return ("b1",)
    if condition == "remind-all":
        return ("remind",)
    raise ValueError(f"unknown direct condition {condition}")


def _run_once(model, tokenizer, prepared, links, eos):
    ids, _first, _record = f.link2.run_link2(
        model,
        prepared["cache"],
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        links=links,
        hist=None,
    )
    return ids


def _a_specs(args, tokenizer):
    items = [
        item
        for item in section7.build_items(args.questions, args.natural_raw, args.scenarios)[2]
        if item["scenario"] == "A"
    ]
    if len(items) != 134:
        raise ValueError(f"expected 134 A items, got {len(items)}")
    if args.max_segments is not None:
        items = items[: args.max_segments]
    specs = []
    for item in items:
        messages, _skipped = a._messages(item, "none")
        prepared = s17._prepare_messages(
            tokenizer,
            messages,
            target_index=None,
            preserve_thinking=False,
        )
        rule = s24_d._ab_rule(prepared, item)
        pairs = [
            (
                str(messages[int(item["rule_index"])]["content"]),
                str(messages[int(item["final_update_index"])]["content"]),
            )
        ]
        for condition in ("b1", "remind-all"):
            selected = messages
            if condition == "remind-all":
                selected = [dict(message) for message in messages]
                selected[-1]["content"] = remind(selected[-1]["content"], pairs)
                prepared_condition = s17._prepare_messages(
                    tokenizer,
                    selected,
                    target_index=None,
                    preserve_thinking=False,
                )
            else:
                prepared_condition = prepared
            specs.append(
                {
                    "key": f"a|{item['item_id']}|{condition}",
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                    "query_kind": "target",
                    "condition": condition,
                    "prepared": prepared_condition,
                    "rules": [rule],
                    "checks": lambda reply, item=item: section7.check_item_reply(item, reply),
                }
            )
    return specs


def remind(query: str, pairs):
    from scripts.s26_d16_core import remind_all

    return remind_all(query, pairs)


def _f_specs(args, tokenizer, r_count, conditions):
    records = [
        record for record in f._records(args.f_data) if int(record["r_count"]) == r_count
    ]
    if args.max_segments is not None:
        records = records[: args.max_segments]
    specs = []
    for record in records:
        rules, keep = f._rule_models(record)
        pairs = [
            (
                str(record["messages"][int(rule["rule_index"])]["content"]),
                str(record["messages"][int(rule["update_index"])]["content"]),
            )
            for rule in rules
        ]
        for query_kind, query in f._queries(record):
            base = f._prepare(tokenizer, record, rules, "none", query, False)
            prepared_rules = s24_d._f_rules(base, record)
            for condition in conditions:
                if condition == "remind-all":
                    prepared = f._prepare(
                        tokenizer,
                        record,
                        rules,
                        "none",
                        remind(query, pairs),
                        False,
                    )
                else:
                    prepared = base
                specs.append(
                    {
                        "key": f"f{r_count}|{record['base_id']}|{query_kind}|{condition}",
                        "base_id": record["base_id"],
                        "group": record["group"],
                        "query_kind": query_kind,
                        "condition": condition,
                        "prepared": prepared,
                        "rules": prepared_rules,
                        "checks": lambda reply, record=record, rules=rules, keep=keep, query_kind=query_kind: f._checks(
                            record, rules, keep, query_kind, reply
                        ),
                    }
                )
    return specs


def _e_specs(args, tokenizer):
    records = e._records(argparse.Namespace(questions=args.questions, scenarios=args.scenarios))
    if args.max_segments is not None:
        records = records[: args.max_segments]
    specs = []
    for record in records:
        rules, keep = e._rule_models(record)
        base = e._prepare(tokenizer, record, rules, "none", False)
        prepared_rules = []
        for rule in rules:
            msg, action, update = e._indices(base, rule)
            prepared_rules.append(
                {
                    "rule_index": int(rule["rule_index"]),
                    "update_index": int(rule["update_index"]),
                    "msg": msg,
                    "action": action,
                    "update": update,
                }
            )
        pairs = [
            (
                str(record["messages"][int(rule["rule_index"])]["content"]),
                str(record["messages"][int(rule["update_index"])]["content"]),
            )
            for rule in rules
        ]
        for condition in CONDITIONS:
            if condition == "remind-all":
                messages = e._messages(record, rules, "none")
                messages[-1]["content"] = remind(messages[-1]["content"], pairs)
                prepared = s17._prepare_messages(
                    tokenizer,
                    messages,
                    target_index=None,
                    preserve_thinking=False,
                )
            else:
                prepared = base
            specs.append(
                {
                    "key": f"e|{record['base_id']}|{record['query_kind']}|{condition}",
                    "base_id": record["base_id"],
                    "group": record["group"],
                    "query_kind": record["query_kind"],
                    "condition": condition,
                    "prepared": prepared,
                    "rules": prepared_rules,
                    "checks": lambda reply, record=record, rules=rules, keep=keep: e._checks(
                        record, rules, keep, reply
                    ),
                }
            )
    return specs


def _d_map(path: Path):
    return {
        (row["base_id"], row["query_label"]): row
        for row in s20.read_jsonl(path)
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S26 D16 generation requires CUDA_VISIBLE_DEVICES=1")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    metrics_path = args.out / "s26_d16_generation_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite S26 generation metrics")
    progress_path = args.out / "progress.json"
    _save(progress_path, {"status": "loading"})

    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        if args.category == "a":
            specs = _a_specs(args, tokenizer)
        elif args.category == "f1":
            specs = _f_specs(args, tokenizer, 1, ("b1", "remind-all"))
        elif args.category == "f8":
            specs = _f_specs(args, tokenizer, 8, CONDITIONS)
        else:
            specs = _e_specs(args, tokenizer)

        d_values = {}
        if args.category in {"f8", "e8"}:
            if args.category == "f8":
                d_values.update(_d_map(args.d_f_target))
                d_values.update(_d_map(args.d_f_keep))
            else:
                d_values.update(_d_map(args.d_e))

        rows_dir = args.out / "rows"
        rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        generated = []
        completed = 0
        by_signature = {}
        for path in rows_dir.glob("*.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            signature = (
                row["base_id"],
                row["query_kind"],
                tuple(row["descriptor"]),
            )
            by_signature.setdefault(signature, row)
            generated.append(row)
        generated_keys = {row["key"] for row in generated}
        completed = len(generated)
        for spec in specs:
            row_path = rows_dir / f"{_safe(spec['key'])}.json"
            if spec["key"] in generated_keys:
                continue
            condition = spec["condition"]
            copied_from = None
            if condition in VARIANTS:
                drow = d_values[(spec["base_id"], spec["query_kind"])]
                descriptor = _descriptor(spec["rules"], drow["d_values"], condition, args.theta2)
                links, _winner = variant_links(
                    spec["rules"], drow["d_values"], condition, args.theta2, "cuda:0"
                )
            else:
                descriptor = _direct_descriptor(condition)
                links = _links(spec["rules"], condition)
            drow = d_values.get((spec["base_id"], spec["query_kind"])) if condition in VARIANTS else None
            signature = (spec["base_id"], spec["query_kind"], descriptor)
            prior = by_signature.get(signature)
            if prior is not None and condition != "remind-all":
                reply_ids = prior["output_token_ids_private"]
                reply = prior["reply_private"]
                checks = prior["checks"]
                copied_from = prior["condition"]
                input_tokens = prior["input_tokens"]
            else:
                cache = s21_core.read_prefix(model, spec["prepared"]["prefix_ids"])
                spec["prepared"]["cache"] = cache
                try:
                    reply_ids = _run_once(model, tokenizer, spec["prepared"], links, eos)
                finally:
                    del spec["prepared"]["cache"]
                    del cache
                reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
                checks = spec["checks"](reply)
                input_tokens = len(spec["prepared"]["full_ids"])
            row = {
                "key": spec["key"],
                "base_id": spec["base_id"],
                "group": spec["group"],
                "query_kind": spec["query_kind"],
                "condition": condition,
                "checks": checks,
                "output_token_ids_private": reply_ids,
                "reply_private": reply,
                "descriptor": list(descriptor),
                "copied_from": copied_from,
                "generated_tokens": len(reply_ids),
                "input_tokens": input_tokens,
                "d_values": None if drow is None else drow["d_values"],
                "theta": (
                    None
                    if drow is None
                    else 0.4067939519882202
                    if condition in {"D16", "D16n"}
                    else args.theta2
                ),
                "winner": None if drow is None else drow["winner"],
            }
            if "item_id" in spec:
                row["item_id"] = spec["item_id"]
            _save(row_path, row)
            generated.append(row)
            generated_keys.add(spec["key"])
            by_signature.setdefault(signature, row)
            completed += 1
            _save(
                progress_path,
                {
                    "status": "running",
                    "rows": completed,
                    "expected": len(specs),
                    "last": spec["key"],
                },
            )

        merged_path = args.out / "responses_private.jsonl"
        with merged_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in generated:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        report = {
            "phase": "S26_D16_generation",
            "category": args.category,
            "rows": len(generated),
            "complete": len(generated) == len(specs),
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "dtype": "bfloat16",
                "theta": 0.4067939519882202,
                "theta2": args.theta2,
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        _save(metrics_path, report)
        print(json.dumps({"category": args.category, "rows": len(generated)}, indent=2))
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=("a", "f1", "f8", "e8"), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--f-data", type=Path)
    parser.add_argument("--d-f-target", type=Path)
    parser.add_argument("--d-f-keep", type=Path)
    parser.add_argument("--d-e", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--theta2", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-segments", type=int)
    args = parser.parse_args()
    if args.category in {"f1", "f8"} and args.f_data is None:
        parser.error("--f-data is required for F runs")
    if args.category == "f8" and (args.d_f_target is None or args.d_f_keep is None):
        parser.error("--d-f-target and --d-f-keep are required for f8")
    if args.category == "e8" and args.d_e is None:
        parser.error("--d-e is required for e8")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
