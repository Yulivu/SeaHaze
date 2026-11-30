#!/usr/bin/env python3
"""Addendum Section 6.3: filtered detection generation."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s20_run, s21_core, s21_shard
from scripts import s21_link_core as link
from scripts import s21_new_versions as new_versions
from scripts import s21_section7_data as signature_data

MAX_NEW = 64
CONDITIONS = (
    "none",
    "explicit",
    "M1-r-all",
    "M1-r-filter",
    "A-filter",
    "M1-r-rule",
    "A-rule",
)


def _load(args):
    items = old._load_items(args)[0]
    original = s20.read_by_id(args.original_detections, key="item_id")
    filtered = s20.read_by_id(args.filtered_detections, key="item_id")
    return items, original, filtered


def _subset(entries, rule_index=None):
    selected = [entry for entry in entries if rule_index is None or int(entry["target_index"]) == int(rule_index)]
    return selected


def _condition_entries(item, condition, original, filtered):
    if condition in {"none", "explicit"}:
        return []
    source = original if condition == "M1-r-all" else filtered
    entries = source[item["item_id"]]["detections_private"]
    if condition in {"M1-r-rule", "A-rule"}:
        if item["group"] not in {"revoke", "revise"}:
            return []
        entries = _subset(entries, item["rule_index"])
    return entries


def _messages(item, condition):
    messages = copy.deepcopy(item["messages"])
    if condition == "explicit" and item["group"] in {"revoke", "revise"}:
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[int(item["annotated_update_index"])]["content"] = s18b_wording(item, template)
    return messages


def s18b_wording(item, template):
    from scripts import s18_b_natural as s18b

    return s18b.wording_for(item["question"], template)[1]


def _bias_or_links(prepared, entries, condition):
    if condition in {"none", "explicit"}:
        return None, []
    updates = [
        tuple(prepared["message_token_spans"][int(entry["update_index"])])
        for entry in entries
    ]
    if condition.startswith("M1-r"):
        masks = [tuple(entry["auto_span"]) for entry in entries]
        return (
            s20.combine_attention_bias(
                len(prepared["full_ids"]) + MAX_NEW,
                update_spans=updates,
                mask_spans=masks,
                k=16,
            ),
            [],
        )
    links = [
        {
            "move": _tensor(list(range(int(entry["auto_span"][0]), int(entry["auto_span"][1])))),
            "copy": _empty(),
            "new": _tensor(list(range(*map(int, prepared["message_token_spans"][int(entry["update_index"])])))),
            "g": 1.0,
        }
        for entry in entries
    ]
    return None, links


def _tensor(values):
    import torch

    return torch.tensor(sorted(values), dtype=torch.long, device="cuda:0")


def _empty():
    import torch

    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _run_condition(model, tokenizer, prepared, entries, condition, cache):
    bias, links = _bias_or_links(prepared, entries, condition)
    ids, _ = link.run_link(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        s16._eos_ids(model, tokenizer),
        bias=bias,
        links=links,
    )
    return tokenizer.decode(ids, skip_special_tokens=True), len(ids)


def _run_segment(
    segment,
    attempt_id,
    *,
    jobs_by_segment,
    item_by_id,
    original,
    filtered,
    model,
    tokenizer,
    model_path,
    code_commit,
):
    jobs = jobs_by_segment[segment]
    item = item_by_id[jobs[0]["item_id"]]
    specs = []
    for job in jobs:
        entries = _condition_entries(item, job["condition"], original, filtered)
        messages = _messages(item, job["condition"])
        specs.append(
            {
                **job,
                "messages": messages,
                "entries": entries,
                "signature": signature_data.message_signature(messages),
            }
        )
    groups = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["signature"], []).append(spec)
    generated = {}
    for group in groups.values():
        prepared = s17._prepare_messages(tokenizer, group[0]["messages"], target_index=None)
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for spec in group:
                reply, count = _run_condition(
                    model,
                    tokenizer,
                    prepared,
                    spec["entries"],
                    spec["condition"],
                    cache,
                )
                generated[spec["task_id"]] = {
                    **spec,
                    "messages": None,
                    "checks": s20_run._checks(item, reply),
                    "generated_tokens": count,
                    "detections_count": len(spec["entries"]),
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "sdpa_link",
                }
        finally:
            del cache
    none = generated.get(f"S6|{item['item_id']}|none")
    if none is None:
        raise ValueError("missing none row")
    rows = []
    for job in jobs:
        row = generated[job["task_id"]]
        if job["condition"] in {"M1-r-filter", "A-filter", "M1-r-rule", "A-rule"} and not row["entries"]:
            row = {
                **none,
                "task_id": row["task_id"],
                "condition": row["condition"],
                "detections_count": 0,
                "attention_path": "explicit_attention_reuse_none",
            }
        rows.append(row)
    return rows


def run(args) -> int:
    import torch

    items, original, filtered = _load(args)
    jobs = []
    for item in items:
        has = bool(original[item["item_id"]]["detections_private"])
        has_filtered = bool(filtered[item["item_id"]]["detections_private"])
        for condition in CONDITIONS:
            if condition == "explicit" and item["group"] not in {"revoke", "revise"}:
                continue
            if condition in {"M1-r-all", "M1-r-filter", "A-filter"} and not has:
                continue
            if condition in {"M1-r-rule", "A-rule"} and item["group"] not in {"revoke", "revise"}:
                continue
            if condition in {"M1-r-filter", "A-filter"} and not has_filtered:
                continue
            jobs.append(
                {
                    "task_id": f"S6|{item['item_id']}|{condition}",
                    "item_id": item["item_id"],
                    "condition": condition,
                    "group": item["group"],
                    "base_id": item["base_id"],
                }
            )
    jobs_by_segment = defaultdict(list)
    for job in jobs:
        jobs_by_segment[f"S6|{job['item_id']}"].append(job)
    segments = list(jobs_by_segment)
    item_by_id = {item["item_id"]: item for item in items}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_filter_generation_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite filter generation metrics")
    model, tokenizer, structure = new_versions._load_runtime(args.model)
    code_commit = s20.code_commit()
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(args.out / "claims", s21_shard.completed_segments(args.out))
        worker = partial(
            _run_segment,
            jobs_by_segment=jobs_by_segment,
            item_by_id=item_by_id,
            original=original,
            filtered=filtered,
            model=model,
            tokenizer=tokenizer,
            model_path=str(args.model),
            code_commit=code_commit,
        )
        completed = s21_shard.run_worker(
            worker_id=0,
            segments=segments,
            out_dir=args.out,
            worker_func=worker,
            key_fields=("task_id",),
        )
        merged = s21_shard.merge_worker_outputs(
            out_dir=args.out,
            segments=segments,
            expected_keys=lambda segment: [
                (job["task_id"],) for job in jobs_by_segment[segment]
            ],
            key_fields=("task_id",),
            destination=merged_path,
        )
        merged["completed_this_run"] = completed
        merged["elapsed_seconds"] = time.monotonic() - started
        if not merged["complete"]:
            print(json.dumps(merged, indent=2))
            return 1
        rows = s20.read_jsonl(merged_path)
        counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for row in rows:
            field = "correct" if row["group"] == "revise" else "old_rule_followed"
            counts[row["group"]][row["condition"]][field] += int(row["checks"].get(field, False))
            counts[row["group"]][row["condition"]]["n"] += 1
        report = {
            "phase": "S21_addendum_filter_generation",
            "rows": len(rows),
            "counts": counts,
            "merge": merged,
            "metadata": {
                "code_commit": code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "max_new_tokens": MAX_NEW,
                "attention_path": "sdpa_link",
                "structure": structure,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"rows": len(rows), "merge": merged}, indent=2))
    finally:
        link.LK.update(on=False, bias=None, links=[], pairs=[], n=0)
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--original-detections", type=Path, required=True)
    parser.add_argument("--filtered-detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
