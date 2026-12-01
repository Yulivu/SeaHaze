#!/usr/bin/env python3
"""Run one shard of the Supplement 22 F parallel probe."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import OrderedDict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core
from scripts import s22_f_run as f
from scripts.s21_section7_data import message_signature
from scripts.s22_gate_check import history_span

PROBE_CONDITIONS = ("none", "route", "b1")


def _records(path):
    rows = s20.read_jsonl(path)
    bases = sorted(
        {
            str(row["base_id"])
            for row in rows
            if int(row["r_count"]) == 8
        }
    )[:8]
    by_base = {
        str(row["base_id"]): row
        for row in rows
        if int(row["r_count"]) == 8 and str(row["base_id"]) in bases
    }
    if len(by_base) != 8:
        raise ValueError(f"expected 8 probe base dialogues, got {len(by_base)}")
    return [by_base[base_id] for base_id in bases]


def _run_segment(model, tokenizer, record, eos):
    rules, keep = f._rule_models(record)
    specs = []
    for query_kind, query in f._queries(record):
        for condition in PROBE_CONDITIONS:
            prepared = f._prepare(
                tokenizer,
                record,
                rules,
                condition,
                query,
                False,
            )
            specs.append(
                {
                    "task_id": (
                        f"PROBE|{record['base_id']}|{query_kind}|{condition}"
                    ),
                    "query_kind": query_kind,
                    "condition": condition,
                    "prepared": prepared,
                    "signature": message_signature(prepared["messages"]),
                }
            )
    groups = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["signature"], []).append(spec)
    rows = []
    for group in groups.values():
        prepared = group[0]["prepared"]
        hist = history_span(tokenizer, prepared)
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for spec in group:
                values = f._run_condition(
                    model,
                    tokenizer,
                    prepared,
                    record,
                    rules,
                    keep,
                    spec["condition"],
                    spec["query_kind"],
                    cache,
                    eos,
                    hist,
                )
                rows.append(
                    {
                        "task_id": spec["task_id"],
                        "base_id": record["base_id"],
                        "query_kind": spec["query_kind"],
                        "condition": spec["condition"],
                        **values,
                    }
                )
        finally:
            del cache
    return rows


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("F parallel probe requires CUDA_VISIBLE_DEVICES=1")
    records = _records(args.data)
    assigned = [
        record
        for index, record in enumerate(records)
        if index % args.worker_count == args.worker_index
    ]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    ready = args.ready_dir / f"{args.tag}-{args.worker_index}.ready"
    args.ready_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    model, tokenizer, _structure = f._load_runtime(args.model)
    try:
        ready.write_text(str(os.getpid()), encoding="utf-8")
        deadline = time.monotonic() + 180
        while len(list(args.ready_dir.glob(f"{args.tag}-*.ready"))) < args.worker_count:
            if time.monotonic() > deadline:
                raise TimeoutError("parallel probe workers did not all become ready")
            time.sleep(0.2)
        started = time.monotonic()
        rows = []
        for record in assigned:
            rows.extend(_run_segment(model, tokenizer, record, s16._eos_ids(model, tokenizer)))
        elapsed = time.monotonic() - started
        path = args.out / f"worker-{args.worker_index}.jsonl"
        if path.exists():
            raise FileExistsError("refusing to overwrite probe shard")
        with path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        (args.out / f"worker-{args.worker_index}.meta.json").write_text(
            json.dumps({"elapsed_seconds": elapsed, "rows": len(rows)}) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"worker": args.worker_index, "rows": len(rows), "elapsed": elapsed}))
    finally:
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ready-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--worker-count", type=int, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
