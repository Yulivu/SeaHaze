#!/usr/bin/env python3
"""Replay same-run none replies to average attention over all answer rows."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core, s24_d, s33_common
from scripts import s22_f_run as f


def _capture(model, cache, prepared, rules, ids):
    import torch

    if not ids:
        raise ValueError("none response is empty")
    old = sorted({int(value) for rule in rules for value in rule["action"]})
    new = sorted({int(value) for rule in rules for value in rule["update"]})
    if set(old) & set(new):
        raise ValueError("old and new attention spans overlap")
    total_keys = len(prepared["full_ids"]) + len(ids) - 1
    assigned = [(index, index + 1) for index in sorted(set(old) | set(new))]
    spans = {
        "old": [(index, index + 1) for index in old],
        "new": [(index, index + 1) for index in new],
        "other": s16._complement_spans(total_keys, assigned),
    }
    replay_ids = list(prepared["tail_ids"]) + list(ids[:-1])
    s16.CTX.update(
        capture=True,
        capture_query_span=None,
        spans=spans,
        store={},
        bias=None,
        head_bias=None,
        sub_links=None,
        probe_links=None,
    )
    try:
        with torch.no_grad():
            model(
                input_ids=s16._ids_tensor(replay_ids),
                past_key_values=copy.deepcopy(cache),
                use_cache=False,
            )
        store = s16.CTX["store"]
        sums = torch.zeros(3, dtype=torch.float64)
        count = 0
        for value in store.values():
            selected = value[:, -len(ids) :, :].double()
            sums += selected.sum(dim=(0, 1))
            count += selected.shape[0] * selected.shape[1]
        means = (sums / max(1, count)).tolist()
    finally:
        s16.CTX.update(
            capture=False,
            capture_query_span=None,
            spans=None,
            store=None,
        )
    output = {}
    for index, name in enumerate(("old", "new", "other")):
        output[f"{name}_before"] = float(means[index])
        output[f"{name}_after"] = float(means[index])
    return output


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S33 attention replay requires CUDA_VISIBLE_DEVICES=1")
    records = [row for row in s20.read_jsonl(args.data) if int(row["r_count"]) == 8]
    if len(records) != 67:
        raise ValueError(f"expected 67 R=8 records, got {len(records)}")
    model, tokenizer, structure = f._load_runtime(args.model)
    started = time.monotonic()
    values = []
    query_index = 0
    try:
        for record in records:
            _rules, _keep = f._rule_models(record)
            for _query_kind, query in f._queries(record):
                path = args.rows / f"{query_index:03d}_none.json"
                row = json.loads(path.read_text(encoding="utf-8"))
                rules = f._rule_models(record)[0]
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
                    value = _capture(
                        model,
                        cache,
                        prepared,
                        prepared_rules,
                        list(row["output_token_ids_private"]),
                    )
                finally:
                    del cache, prepared, prepared_rules
                values.append(value)
                query_index += 1
                if query_index % 20 == 0 or query_index == 201:
                    print(
                        json.dumps(
                            {
                                "phase": "S33_none_attention",
                                "completed": query_index,
                                "total": 201,
                            }
                        ),
                        flush=True,
                    )
        summary = {
            key: sum(value[key] for value in values) / len(values)
            for key in s33_common.ATTENTION_KEYS
        } | {"items": len(values)}
        report = {
            "phase": "S33_none_attention",
            "none": summary,
            "metadata": {
                "code_commit": args.code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "greedy": True,
                "dtype": "bfloat16",
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        s33_common.save_json(args.out, report)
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
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
