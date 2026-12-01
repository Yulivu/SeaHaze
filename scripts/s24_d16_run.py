#!/usr/bin/env python3
"""Supplement 24 Section 5: b1, D16, and oracle upper-bound generation."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core, s24_d, s24_replay
from scripts import s22_f_run as f

MAX_NEW = 48


def _records(path):
    return [
        row
        for row in s20.read_jsonl(path)
        if int(row["r_count"]) == 8
    ]


def _d_map(path):
    return {
        (row["base_id"], row["query_label"]): row
        for row in s20.read_jsonl(path)
    }


def _b1_links(rules, device):
    return [
        s24_replay._rule_link(rule, "b", 1.0, device)
        for rule in rules
    ]


def _upper_links(rules, device):
    links = []
    for index, rule in enumerate(rules):
        links.append(
            s24_replay._rule_link(
                rule,
                "L" if index == 0 else "b",
                16.0 if index == 0 else 1.0,
                device,
            )
        )
    return links


def _run(model, tokenizer, prepared, rules, keep, query_kind, links, cache, eos):
    ids, _first, _record = s24_replay.s22_link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        links=links,
        hist=None,
    )
    reply = tokenizer.decode(ids, skip_special_tokens=True)
    return f._checks(
        {"group": rules[0]["group"]},
        rules,
        keep,
        query_kind,
        reply,
    )


def run(args) -> int:
    import torch

    records = _records(args.data)
    d_target = _d_map(args.d_target)
    d_keep = _d_map(args.d_keep)
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    rows = []
    try:
        for record in records:
            rules, keep = f._rule_models(record)
            for query_kind, query in f._queries(record):
                prepared = f._prepare(
                    tokenizer,
                    record,
                    rules,
                    "none",
                    query,
                    False,
                )
                prepared_rules = s24_d._f_rules(prepared, record)
                cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                try:
                    b1_checks = _run(
                        model,
                        tokenizer,
                        prepared,
                        rules,
                        keep,
                        query_kind,
                        _b1_links(prepared_rules, "cuda:0"),
                        cache,
                        eos,
                    )
                    rows.append(
                        {
                            "base_id": record["base_id"],
                            "group": record["group"],
                            "query_kind": query_kind,
                            "condition": "b1",
                            "checks": b1_checks,
                            "copied_from": None,
                        }
                    )
                    drow = (d_target if query_kind.startswith("target") else d_keep)[
                        (record["base_id"], query_kind)
                    ]
                    if float(drow["max_d"]) <= args.theta:
                        d16_checks = copy.deepcopy(b1_checks)
                        copied = "b1"
                    else:
                        d16_links, winner = s24_replay.build_d16_links(
                            prepared_rules,
                            drow["d_values"],
                            args.theta,
                            "cuda:0",
                        )
                        d16_checks = _run(
                            model,
                            tokenizer,
                            prepared,
                            rules,
                            keep,
                            query_kind,
                            d16_links,
                            cache,
                            eos,
                        )
                        copied = None
                    rows.append(
                        {
                            "base_id": record["base_id"],
                            "group": record["group"],
                            "query_kind": query_kind,
                            "condition": "D16",
                            "checks": d16_checks,
                            "copied_from": copied,
                        }
                    )
                    if query_kind.startswith("target"):
                        if float(drow["max_d"]) > args.theta and int(drow["winner"]) == 0:
                            upper_checks = copy.deepcopy(d16_checks)
                            upper_copied = "D16"
                        else:
                            upper_checks = _run(
                                model,
                                tokenizer,
                                prepared,
                                rules,
                                keep,
                                query_kind,
                                _upper_links(prepared_rules, "cuda:0"),
                                cache,
                                eos,
                            )
                            upper_copied = None
                        rows.append(
                            {
                                "base_id": record["base_id"],
                                "group": record["group"],
                                "query_kind": query_kind,
                                "condition": "upper",
                                "checks": upper_checks,
                                "copied_from": upper_copied,
                            }
                        )
                finally:
                    del cache
        table = {}
        for condition in ("b1", "D16", "upper"):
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
            fields = {
                "target_revise_correct": sum(int(row["checks"]["target_correct"]) for row in revise),
                "target_revise_n": len(revise),
                "target_revoke_correct": sum(int(row["checks"]["target_correct"]) for row in revoke),
                "target_revoke_n": len(revoke),
                "keep_correct": sum(int(row["checks"]["keep_correct"]) for row in keep_rows),
                "keep_n": len(keep_rows),
            }
            fields["total_correct"] = (
                fields["target_revise_correct"]
                + fields["target_revoke_correct"]
                + fields["keep_correct"]
            )
            fields["total_n"] = (
                fields["target_revise_n"]
                + fields["target_revoke_n"]
                + fields["keep_n"]
            )
            table[condition] = fields
        report = {
            "phase": "S24_D16_R8",
            "theta": args.theta,
            "rows": len(rows),
            "table": table,
            "copies": {
                condition: sum(row["copied_from"] is not None for row in rows if row["condition"] == condition)
                for condition in ("b1", "D16", "upper")
            },
            "metadata": {
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "batch_size": 1,
                "max_new_tokens": MAX_NEW,
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        data_path = args.out / "s24_d16_rows.jsonl"
        with data_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        metrics_path = args.out / "s24_d16_metrics.json"
        if metrics_path.exists():
            raise FileExistsError("refusing to overwrite S24 D16 metrics")
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"rows": len(rows), "table": table, "copies": report["copies"]}, indent=2))
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--d-target", type=Path, required=True)
    parser.add_argument("--d-keep", type=Path, required=True)
    parser.add_argument("--theta", type=float, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
