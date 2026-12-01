#!/usr/bin/env python3
"""Supplement 26 Sections 5.2: run the generated development set."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core, s24_d, s24_replay
from scripts import s22_f_run as f
from scripts.s26_d16_core import remind_all, variant_links

MAX_NEW = 48
BASE = ("none", "explicit", "edit", "route", "remind-all", "b1")


def _records(path: Path):
    rows = s20.read_jsonl(path)
    if len(rows) > 120:
        raise ValueError(f"expected at most 120 records, got {len(rows)}")
    return rows


def _queries(record):
    return (
        ("target-1", record["target_queries"][0]),
        ("target-2", record["target_queries"][1]),
        ("keep", record["keep_query"]),
    )


def _pairs(record, rules):
    return [
        (
            str(record["messages"][int(rule["rule_index"])]["content"]),
            str(record["messages"][int(rule["update_index"])]["content"]),
        )
        for rule in rules
    ]


def _condition_inputs(record, rules, condition, y, theta2, prepared, drow=None):
    if condition in {"none", "remind-all", "explicit", "edit"}:
        return None, [], []
    if condition == "route":
        return None, [(rule["update"], rule["action"]) for rule in rules], []
    if condition == "b1":
        return None, [], [s24_replay._rule_link(rule, "b", 1.0, "cuda:0") for rule in rules]
    if condition == "Y":
        if y == "b1":
            return None, [], [s24_replay._rule_link(rule, "b", 1.0, "cuda:0") for rule in rules]
        if drow is None:
            raise ValueError("Y D16 condition requires measured D values")
        links, _winner = variant_links(
            rules,
            drow["d_values"],
            y,
            theta2,
            "cuda:0",
        )
        return None, [], links
    raise ValueError(f"unknown condition input {condition}")


def _generate(model, tokenizer, prepared, cache, eos, bias, pairs, links):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        bias=bias,
        pairs=pairs,
        links=links,
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("new development run requires CUDA_VISIBLE_DEVICES=1")
    selection = json.loads(args.y_selection.read_text(encoding="utf-8"))
    y = str(selection["Y"])
    theta2 = float(selection["theta2"])
    conditions = list(BASE)
    if y != "b1":
        conditions.append("Y")
    records = _records(args.data)
    if args.max_records is not None:
        records = records[: args.max_records]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    metrics_path = args.out / "s26_new_run_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite new-run metrics")
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    progress_path = args.out / "progress.json"
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        for record_index, record in enumerate(records):
            rules, keep = f._rule_models(record)
            for query_kind, query in _queries(record):
                base = f._prepare(tokenizer, record, rules, "none", query, False)
                prepared_rules = s24_d._f_rules(base, record)
                drow = None
                if y != "b1":
                    cache = s21_core.read_prefix(model, base["prefix_ids"])
                    try:
                        drow = s24_d._measure(
                            model,
                            cache,
                            base,
                            prepared_rules,
                            eos,
                        )
                    finally:
                        del cache
                for condition in conditions:
                    path = rows_dir / f"{record_index:03d}_{query_kind}_{condition}.json"
                    if path.exists():
                        continue
                    if condition == "remind-all":
                        prepared = f._prepare(
                            tokenizer,
                            record,
                            rules,
                            "none",
                            remind_all(query, _pairs(record, rules)),
                            False,
                        )
                        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                    elif condition in {"explicit", "edit"}:
                        prepared = f._prepare(
                            tokenizer,
                            record,
                            rules,
                            condition,
                            query,
                            False,
                        )
                        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                    else:
                        prepared = base
                        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                    try:
                        bias, pairs, links = _condition_inputs(
                            record,
                            prepared_rules,
                            condition,
                            y,
                            theta2,
                            prepared,
                            drow,
                        )
                        ids, reply = _generate(
                            model,
                            tokenizer,
                            prepared,
                            cache,
                            eos,
                            bias,
                            pairs,
                            links,
                        )
                    finally:
                        del cache
                    output = {
                        "base_id": record["base_id"],
                        "rule_type": int(record["rule_type"]),
                        "group": record["group"],
                        "query_kind": query_kind,
                        "condition": condition,
                        "checks": f._checks(record, rules, keep, query_kind, reply),
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                        "input_tokens": len(prepared["full_ids"]),
                        "d_values": None if drow is None else drow["d_values"],
                        "winner": None if drow is None else drow["winner"],
                    }
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("w", encoding="utf-8") as handle:
                        os.chmod(handle.name, 0o600)
                        json.dump(output, handle, ensure_ascii=False, separators=(",", ":"))
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp, path)
                    progress_path.write_text(
                        json.dumps(
                            {
                                "rows": len(list(rows_dir.glob("*.json"))),
                                "expected": len(records) * 3 * len(conditions),
                            }
                        )
                        + "\n",
                        encoding="utf-8",
                    )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        table = {}
        for condition in conditions:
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
                "revise_correct": sum(row["checks"]["target_correct"] for row in revise),
                "revise_n": len(revise),
                "revoke_correct": sum(row["checks"]["target_correct"] for row in revoke),
                "revoke_n": len(revoke),
                "keep_correct": sum(row["checks"]["keep_correct"] for row in keep_rows),
                "keep_n": len(keep_rows),
            }
            table[condition]["total_correct"] = (
                table[condition]["revise_correct"]
                + table[condition]["revoke_correct"]
                + table[condition]["keep_correct"]
            )
            table[condition]["total_n"] = (
                table[condition]["revise_n"]
                + table[condition]["revoke_n"]
                + table[condition]["keep_n"]
            )
            table[condition]["by_rule_type"] = {
                str(rule_type): {
                    "target_correct": sum(
                        row["checks"]["target_correct"]
                        for row in selected
                        if int(row.get("rule_type", -1)) == rule_type
                        and row["query_kind"].startswith("target")
                    ),
                    "target_n": sum(
                        row["query_kind"].startswith("target")
                        for row in selected
                        if int(row.get("rule_type", -1)) == rule_type
                    ),
                }
                for rule_type in range(6)
            }
        report = {
            "phase": "S26_new_run",
            "rows": len(rows),
            "records": len(records),
            "Y": y,
            "theta2": theta2,
            "conditions": conditions,
            "table": table,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "dtype": "bfloat16",
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        print(json.dumps({"rows": len(rows), "Y": y, "table": table}, indent=2))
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
    parser.add_argument("--y-selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-records", type=int)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
