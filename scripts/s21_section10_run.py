#!/usr/bin/env python3
"""Supplement 21 Section 10 automatic conditions with explicit attention."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s20_run, s21_core, s21_shard
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7

MAX_NEW_TOKENS = 64


def _load_inputs(args):
    items, answer_heads = old._load_items(args)
    selection = old._load_selection(args.probe_dir / "s20_probe_metrics.json")
    attention = s20.read_by_id(args.probe_dir / "attention_private.jsonl", key="item_id")
    candidates = old._candidate_map(items, attention, selection["score"], selection["k"])
    pair_jobs = old._detection_pair_schedule(items, candidates)
    detections = s20.read_by_id(args.detections, key="item_id")
    rewrites = s20.read_by_id(args.rewrites, key="rewrite_id")
    if len(detections) != 294:
        raise ValueError(f"expected 294 detection rows, got {len(detections)}")
    if len(rewrites) != 656:
        raise ValueError(f"expected 656 rewrite rows, got {len(rewrites)}")
    rewrite_by_item = defaultdict(list)
    for row in rewrites.values():
        rewrite_by_item[row["item_id"]].append(row)
    return items, answer_heads, selection, detections, rewrites, rewrite_by_item, pair_jobs


def _jobs(items, detections):
    jobs = old._condition_schedule(items, detections)
    expected = {
        "none": 294,
        "explicit": 134,
        "R-M1-r-auto": 172,
        "R-rewrite": 172,
    }
    generated = {
        condition: sum(
            not job["reuse_none"] and job["condition"] == condition for job in jobs
        )
        for condition in expected
    }
    if generated != expected:
        raise ValueError(f"unexpected Section 10 generated counts: {generated}")
    return jobs


def _run_segment(
    segment,
    attempt_id,
    *,
    jobs_by_segment,
    item_by_id,
    detections,
    rewrite_by_item,
    model,
    tokenizer,
    model_path,
    code_commit,
):
    jobs = jobs_by_segment[segment]
    if len(jobs) != 1:
        raise ValueError("Section 10 expects one item per segment")
    item = item_by_id[jobs[0]["item_id"]]
    detectable = detections[item["item_id"]]["detections_private"]
    actual_specs = []
    reuse_jobs = []
    for job in jobs:
        if job["reuse_none"]:
            reuse_jobs.append(job)
            continue
        messages = old._messages_for_condition(
            item,
            job,
            rewrite_by_item[item["item_id"]],
        )
        actual_specs.append(
            {
                **job,
                "messages": messages,
                "signature": data.message_signature(messages),
            }
        )
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for spec in actual_specs:
        groups.setdefault(spec["signature"], []).append(spec)
    eos = s16._eos_ids(model, tokenizer)
    generated_rows = {}
    for group in groups.values():
        representative = group[0]
        prepared = s17._prepare_messages(
            tokenizer,
            representative["messages"],
            target_index=None,
        )
        prefix_hash = hashlib.sha256(
            b" ".join(str(value).encode() for value in prepared["prefix_ids"])
        ).hexdigest()
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for job in group:
                bias = old._bias_for_r(
                    prepared,
                    detectable,
                    job["condition"],
                    MAX_NEW_TOKENS,
                )
                ids, _ = s21_core.run_condition(
                    model,
                    cache,
                    prepared["tail_ids"],
                    bias,
                    [],
                    MAX_NEW_TOKENS,
                    eos,
                )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                generated_rows[job["task_id"]] = {
                    **job,
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "checks": s20_run._checks(item, reply),
                    "reply_text_private": reply,
                    "reply_token_ids_private": ids,
                    "generated_tokens": len(ids),
                    "hit_64_token_cap": len(ids) == MAX_NEW_TOKENS,
                    "input_tokens": len(prepared["full_ids"]),
                    "prefix_sha256": prefix_hash,
                    "detections_count": len(detectable),
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "explicit_attention",
                }
        finally:
            del cache
    none_row = generated_rows.get(f"s20-r|{item['item_id']}|none")
    if none_row is None:
        raise ValueError("Section 10 item did not generate none")
    rows = []
    for job in jobs:
        if job["reuse_none"]:
            rows.append(
                {
                    **job,
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "checks": copy.deepcopy(none_row["checks"]),
                    "reply_text_private": none_row["reply_text_private"],
                    "reply_token_ids_private": none_row["reply_token_ids_private"],
                    "generated_tokens": none_row["generated_tokens"],
                    "hit_64_token_cap": none_row["hit_64_token_cap"],
                    "input_tokens": none_row["input_tokens"],
                    "prefix_sha256": none_row["prefix_sha256"],
                    "detections_count": 0,
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "explicit_attention_reuse_none",
                }
            )
        else:
            rows.append(generated_rows[job["task_id"]])
    if {row["task_id"] for row in rows} != {job["task_id"] for job in jobs}:
        raise ValueError(f"{segment}: Section 10 rows do not match schedule")
    return rows


def run(args) -> int:
    import torch

    (
        items,
        answer_heads,
        selection,
        detections,
        rewrites,
        rewrite_by_item,
        pair_jobs,
    ) = _load_inputs(args)
    jobs = _jobs(items, detections)
    jobs_by_segment = defaultdict(list)
    for job in jobs:
        jobs_by_segment[f"S10|{job['item_id']}"].append(job)
    segments = list(jobs_by_segment)
    item_by_id = {item["item_id"]: item for item in items}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_section10_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite Section 10 metrics")
    model, tokenizer, structure = section7._load_runtime(args.model)
    code_commit = s20.code_commit()
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(
            args.out / "claims",
            s21_shard.completed_segments(args.out),
        )
        worker = partial(
            _run_segment,
            jobs_by_segment=jobs_by_segment,
            item_by_id=item_by_id,
            detections=detections,
            rewrite_by_item=rewrite_by_item,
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
        quality = old._quality_rows(model, tokenizer, items, rows, args.out)
        report = old._report(items, rows, detections, pair_jobs, quality, tokenizer)
        report["selection"] = selection
        report["metadata"] = {
            "code_commit": code_commit,
            "model": str(args.model),
            "gpu": "GPU1",
            "dtype": "bfloat16",
            "batch_size": 1,
            "max_new_tokens": MAX_NEW_TOKENS,
            "attention_path": "explicit_attention",
            "W_star": 1,
            "prefix_share": True,
            "answer_heads": [list(value) for value in answer_heads],
            "answer_head_count": len(answer_heads),
            "logical_rows": len(rows),
            "actually_generated_rows": sum(
                row["attention_path"] != "explicit_attention_reuse_none"
                for row in rows
            ),
            "rewrite_rows_reused": len(rewrites),
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "R detection, rewrites, SCORE/K/JUDGE, and answer-attention caches "
                "are reused from the frozen addendum run.",
                "R-M1-r-auto and R-rewrite rows without detections reuse the same-run none row.",
                "R-M*-auto and the DS condition are not run because M*=M1-r and DS-1 failed.",
            ],
        }
        s20.write_private_json(metrics_path, report)
        print(
            json.dumps(
                {
                    "merge": merged,
                    "AU1R": report["AU1R"],
                    "AU2R": report["AU2R"],
                    "AU3R": report["AU3R"]["pass"],
                    "AU4R": report["AU4R"]["pass"],
                },
                indent=2,
            )
        )
    finally:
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
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--rewrites", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
