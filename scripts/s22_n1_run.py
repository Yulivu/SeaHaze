#!/usr/bin/env python3
"""Supplement 23: b1 versus n1 on scenario 己."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core
from scripts import s22_f_run as f
from scripts.s21_section7_data import message_signature
from scripts.s22_gate_check import history_span
from scripts.s22_n1_core import make_links3, phrase_tokens

MAX_NEW = 48
STAGE1 = ("b1", "n1")
STAGE2 = ("explicit", "b1", "n1")


def _records(data, stage):
    rows = s20.read_jsonl(data)
    chosen = [row for row in rows if int(row["r_count"]) == 8]
    if stage == 1:
        chosen = [row for row in chosen if row["group"] == "revise"]
    if len(chosen) != (29 if stage == 1 else 67):
        raise ValueError(f"unexpected stage {stage} record count: {len(chosen)}")
    return sorted(chosen, key=lambda row: row["base_id"])


def _links(prepared, rules, condition, device, missing):
    edges = []
    msg_idx = {}
    what_idx = {}
    order = {}
    new_idx = {}
    for rule in rules:
        target = int(rule["rule_index"])
        update = int(rule["update_index"])
        msg, action, update_tokens = f._indices(prepared, rule)
        edges.append((target, update))
        msg_idx[target] = msg
        msg_idx[update] = update_tokens
        what_idx[target] = action
        order[target] = target
        order[update] = update
        is_n1_rule = rule is rules[0] or rule in rules[1::2]
        if condition == "n1" and is_n1_rule and rule.get("new"):
            tokens = phrase_tokens(prepared, update, str(rule["new"]))
            if tokens:
                new_idx[update] = tokens
            elif rule is rules[0]:
                missing["target"] += 1
            else:
                missing["other"] += 1
    return make_links3(
        edges=edges,
        what_idx=what_idx,
        msg_idx=msg_idx,
        order=order,
        shape="b",
        g=1.0,
        gate="const",
        device=device,
        new_idx=new_idx if condition == "n1" else None,
    )


def _run_condition(
    model,
    tokenizer,
    prepared,
    rules,
    keep,
    condition,
    query_kind,
    cache,
    eos,
    hist,
):
    missing = {"target": 0, "other": 0}
    links = [] if condition == "explicit" else _links(
        prepared, rules, condition, "cuda:0", missing
    )
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        links=links,
        hist=hist,
    )
    reply = tokenizer.decode(ids, skip_special_tokens=True)
    return {
        "checks": _checks(rules, keep, query_kind, reply),
        "generated_tokens": len(ids),
        "hit_48_token_cap": len(ids) == MAX_NEW,
        "n1_phrase_missing_target": missing["target"],
        "n1_phrase_missing_other": missing["other"],
    }


def _checks(rules, keep, query_kind, reply):
    # Reuse the exact F check logic with the record group already represented in rules[0].
    synthetic_record = {"group": rules[0]["group"]}
    return f._checks(synthetic_record, rules, keep, query_kind, reply)


def _run_segment(
    segment,
    attempt_id,
    *,
    records_by_segment,
    stage,
    model,
    tokenizer,
    model_path,
    code_commit,
    preserve_thinking,
):
    record = records_by_segment[segment]
    rules, keep = f._rule_models(record)
    conditions = STAGE1 if stage == 1 else STAGE2
    queries = [
        ("target-1", record["target_queries"][0]),
        ("target-2", record["target_queries"][1]),
    ]
    if stage == 2:
        # Stage 2 also includes the keep query and all conditions.
        queries.append(("keep", "Thank you so much, I really mean it."))
    specs = []
    for query_kind, query in queries:
        for condition in conditions:
            prepared = f._prepare(
                tokenizer,
                record,
                rules,
                condition,
                query,
                preserve_thinking,
            )
            specs.append(
                {
                    "task_id": (
                        f"S23|S{stage}|{record['base_id']}|{query_kind}|{condition}"
                    ),
                    "query_kind": query_kind,
                    "condition": condition,
                    "query": query,
                    "prepared": prepared,
                    "signature": message_signature(prepared["messages"]),
                }
            )
    groups = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["signature"], []).append(spec)
    eos = s16._eos_ids(model, tokenizer)
    rows = []
    for group in groups.values():
        prepared = group[0]["prepared"]
        hist = history_span(tokenizer, prepared)
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for spec in group:
                values = _run_condition(
                    model,
                    tokenizer,
                    prepared,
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
                        "attempt_id": attempt_id,
                        "segment": segment,
                        "base_id": record["base_id"],
                        "group": record["group"],
                        "r_count": 8,
                        "query_kind": spec["query_kind"],
                        "condition": spec["condition"],
                        "code_commit": code_commit,
                        "model_path": model_path,
                        **values,
                    }
                )
        finally:
            del cache
    return rows


def _report(rows, stage, model):
    conditions = STAGE1 if stage == 1 else STAGE2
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
        keep = [row for row in selected if row["query_kind"] == "keep"]
        table[condition] = {
            "target_revise_correct": sum(
                int(row["checks"]["target_correct"]) for row in revise
            ),
            "target_revise_n": len(revise),
            "target_revoke_correct": sum(
                int(row["checks"]["target_correct"]) for row in revoke
            ),
            "target_revoke_n": len(revoke),
            "keep_correct": sum(int(row["checks"]["keep_correct"]) for row in keep),
            "keep_n": len(keep),
            "n1_missing_target": sum(
                int(row.get("n1_phrase_missing_target", 0)) for row in selected
            ),
            "n1_missing_other": sum(
                int(row.get("n1_phrase_missing_other", 0)) for row in selected
            ),
        }
    return {
        "phase": "S23_n1",
        "stage": stage,
        "conditions": list(conditions),
        "rows": len(rows),
        "table": table,
        "metadata": {"model": str(model)},
    }


def run(args) -> int:
    import torch

    records = _records(args.data, args.stage)
    records_by_segment = {
        f"S23|S{args.stage}|{record['base_id']}": record for record in records
    }
    segments = list(records_by_segment)
    if args.worker_count == 2:
        segments = [
            segment for index, segment in enumerate(segments)
            if index % 2 == args.worker_index
        ]
    if args.worker_count not in {1, 2}:
        raise ValueError("worker count must be 1 or 2")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    meta_path = args.out / f"s23_s{args.stage}_metrics.json"
    if meta_path.exists():
        raise FileExistsError("refusing to overwrite S23 metrics")
    model, tokenizer, structure = f._load_runtime(args.model)
    started = time.monotonic()
    try:
        worker = partial(
            _run_segment,
            records_by_segment=records_by_segment,
            stage=args.stage,
            model=model,
            tokenizer=tokenizer,
            model_path=str(args.model),
            code_commit=s20.code_commit(),
            preserve_thinking=False if args.qwen38 else None,
        )
        rows = []
        for segment in segments:
            rows.extend(worker(segment, f"pid-{os.getpid()}"))
        path = args.out / f"worker-{args.worker_index}.jsonl"
        if path.exists():
            raise FileExistsError("refusing to overwrite S23 shard")
        with path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        report = _report(rows, args.stage, args.model)
        report["elapsed_seconds"] = time.monotonic() - started
        report["metadata"]["structure"] = structure
        if args.worker_count == 1:
            s20.write_private_json(meta_path, report)
        print(json.dumps({"stage": args.stage, "rows": len(rows), "out": str(path)}, indent=2))
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--qwen38", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
