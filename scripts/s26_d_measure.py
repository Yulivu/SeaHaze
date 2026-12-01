#!/usr/bin/env python3
"""Supplement 26: measure new F-R1 and E-R8 dependence rows."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core, s24_d
from scripts import s22_e_screen as e
from scripts import s22_f_run as f


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _f1_rows(model, tokenizer, data_path: Path, progress: Path, max_records=None):
    records = [
        record for record in f._records(data_path) if int(record["r_count"]) == 1
    ]
    if max_records is not None:
        records = records[:max_records]
    rows = []
    eos = s16._eos_ids(model, tokenizer)
    for record in records:
        rules, _keep = f._rule_models(record)
        for query_label, query in f._queries(record):
            prepared = f._prepare(tokenizer, record, rules, "none", query, False)
            prepared_rules = s24_d._f_rules(prepared, record)
            cache = s21_core.read_prefix(model, prepared["prefix_ids"])
            try:
                measured = s24_d._measure(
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
                    "category": "f1",
                    "base_id": record["base_id"],
                    "group": record["group"],
                    "query_label": query_label,
                    **measured,
                }
            )
            _save(progress, {"category": "f1", "rows": len(rows), "expected": 201})
    return rows


def _e_rows(
    model,
    tokenizer,
    questions: Path,
    scenarios: Path,
    progress: Path,
    max_records=None,
):
    records = e._records(
        argparse.Namespace(questions=questions, scenarios=scenarios)
    )
    if max_records is not None:
        records = records[:max_records]
    rows = []
    eos = s16._eos_ids(model, tokenizer)
    for record in records:
        rules, _keep = e._rule_models(record)
        prepared = e._prepare(tokenizer, record, rules, "none", False)
        prepared_rules = []
        for rule in rules:
            msg, action, update = e._indices(prepared, rule)
            prepared_rules.append(
                {
                    "rule_index": int(rule["rule_index"]),
                    "update_index": int(rule["update_index"]),
                    "msg": msg,
                    "action": action,
                    "update": update,
                }
            )
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            measured = s24_d._measure(model, cache, prepared, prepared_rules, eos)
        finally:
            del cache
        rows.append(
            {
                "category": "e8",
                "base_id": record["base_id"],
                "group": record["group"],
                "query_label": record["query_kind"],
                **measured,
            }
        )
        _save(progress, {"category": "e8", "rows": len(rows), "expected": 80})
    return rows


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S26 dependence runner requires CUDA_VISIBLE_DEVICES=1")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    metrics_path = args.out / "s26_d_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite S26 dependence metrics")
    model, tokenizer, structure = f._load_runtime(args.model)
    progress = args.out / "progress.json"
    started = time.monotonic()
    try:
        if args.category == "f1":
            rows = _f1_rows(model, tokenizer, args.f_data, progress, args.max_records)
        else:
            rows = _e_rows(
                model,
                tokenizer,
                args.questions,
                args.scenarios,
                progress,
                args.max_records,
            )
        out_path = args.out / f"s26-d-{args.category}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        report = {
            "phase": "S26_D",
            "category": args.category,
            "rows": len(rows),
            "complete": True,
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
        _save(metrics_path, report)
        print(json.dumps({"category": args.category, "rows": len(rows)}, indent=2))
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=("f1", "e8"), required=True)
    parser.add_argument("--f-data", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--scenarios", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-records", type=int)
    args = parser.parse_args()
    if args.category == "f1" and args.f_data is None:
        parser.error("--f-data is required for f1")
    if args.category == "e8" and (args.questions is None or args.scenarios is None):
        parser.error("--questions and --scenarios are required for e8")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
