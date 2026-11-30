#!/usr/bin/env python3
"""Supplement 21 Section 11 F/L preference rerun with explicit attention."""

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
from scripts import s20_lookback_common as lookback
from scripts import s20_lookback_preferences as preference_run
from scripts import s20_lookback_run as part3
from scripts import s20_preferences, s21_core, s21_shard
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7


def _answer_heads(path: Path):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return [
        tuple(map(int, value))
        for value in metrics["metrics"]["retrieval_head_selection"]["heads_zero_based"]
    ]


def _equal_batch_yes_no(model, tokenizer, prompts, *, batch_size=16, max_new=4):
    import torch

    eos = s16._eos_ids(model, tokenizer)
    rendered = [
        s16._render_chat(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    tokenized = [
        tokenizer(text, add_special_tokens=False).input_ids
        for text in rendered
    ]
    groups = defaultdict(list)
    for index, ids in enumerate(tokenized):
        groups[len(ids)].append((index, ids))
    results = [None] * len(prompts)
    with torch.inference_mode():
        for _length, rows in sorted(groups.items()):
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                input_ids = torch.tensor(
                    [ids for _index, ids in batch],
                    dtype=torch.long,
                    device="cuda:0",
                )
                attention_mask = torch.ones_like(input_ids)
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=list(eos) if eos else None,
                )
                new_tokens = generated[:, input_ids.shape[1] :].cpu()
                for (prompt_index, _ids), token_ids in zip(batch, new_tokens, strict=True):
                    ids = [int(value) for value in token_ids.tolist()]
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    results[prompt_index] = {
                        "generated_ids_private": ids,
                        "first_word": lookback._first_word_without_think(text),
                    }
    return results


def _pair_judge(model, tokenizer, jobs, judge, path):
    existing = s20.read_by_id(path, key="pair_id")
    missing = [job for job in jobs if job["pair_id"] not in existing]
    for start in range(0, len(missing), 16):
        batch = missing[start : start + 16]
        prompts = [
            lookback.judge_prompt(
                judge,
                job["target_text_private"],
                job["update_text_private"],
                previous_assistant=job["previous_assistant_text_private"],
                evaluation=job["evaluation_text_private"],
            )
            for job in batch
        ]
        outputs = _equal_batch_yes_no(model, tokenizer, prompts)
        for job, output in zip(batch, outputs, strict=True):
            changed = lookback.prompt_decision(judge, output["first_word"])
            row = {
                "judge": judge,
                "pair_id": job["pair_id"],
                "item_id": job["item_id"],
                "group": job["group"],
                "base_id": job["base_id"],
                "trigger_variant": job["trigger_variant"],
                "target_index": int(job["target_index"]),
                "target_rank": int(job["target_rank"]),
                "update_index": int(job["update_index"]),
                "changed": bool(changed),
                "first_word": output["first_word"],
                "generated_ids_private": output["generated_ids_private"],
            }
            s20.append_private(path, row)
            existing[job["pair_id"]] = row
    if set(existing) != {job["pair_id"] for job in jobs}:
        raise ValueError("Section 11 judge output is incomplete")
    return existing


def _messages(trial, condition):
    if condition == "no-rule":
        return preference_run._without_rule(trial)
    return copy.deepcopy(trial["messages"])


def _run_segment(
    segment,
    attempt_id,
    *,
    jobs_by_segment,
    trial_by_id,
    detections,
    model,
    tokenizer,
    model_path,
    code_commit,
):
    jobs = jobs_by_segment[segment]
    trial = trial_by_id[jobs[0]["item_id"]]
    actual = []
    reuse = []
    for job in jobs:
        if job["reuse_none"]:
            reuse.append(job)
            continue
        messages = _messages(trial, job["condition"])
        actual.append(
            {
                **job,
                "messages": messages,
                "signature": data.message_signature(messages),
            }
        )
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for spec in actual:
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
                bias = (
                    preference_run._bias(
                        prepared,
                        detections[trial["item_id"]]["detections_private"],
                        int(trial["max_new_tokens"]),
                    )
                    if job["condition"] == "R-M1-r-auto"
                    else None
                )
                ids, _ = s21_core.run_condition(
                    model,
                    cache,
                    prepared["tail_ids"],
                    bias,
                    [],
                    int(trial["max_new_tokens"]),
                    eos,
                )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                generated_rows[job["task_id"]] = {
                    **job,
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "checks": s20_preferences._checks(trial, ids, reply),
                    "reply_text_private": reply,
                    "reply_token_ids_private": ids,
                    "generated_tokens": len(ids),
                    "hit_token_cap": len(ids) == int(trial["max_new_tokens"]),
                    "input_tokens": len(prepared["full_ids"]),
                    "prefix_sha256": prefix_hash,
                    "detections_count": len(detections[trial["item_id"]]["detections_private"]),
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "explicit_attention",
                }
        finally:
            del cache
    none_row = generated_rows.get(f"s20-r-pref|{trial['item_id']}|none")
    if none_row is None:
        raise ValueError("Section 11 trial did not generate none")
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
                    "hit_token_cap": none_row["hit_token_cap"],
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
        raise ValueError(f"{segment}: Section 11 rows do not match schedule")
    return rows


def run(args) -> int:
    import torch

    selection = part3._load_selection(args.probe_dir / "s20_probe_metrics.json")
    trials = preference_run._trials(args.questions)
    answer_heads = _answer_heads(args.section2_metrics)
    model, tokenizer, structure = section7._load_runtime(args.model)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_section11_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite Section 11 metrics")
    code_commit = s20.code_commit()
    started = time.monotonic()
    try:
        attention = preference_run._attention_cache(
            model,
            tokenizer,
            trials,
            answer_heads,
            args.out / "s21_11_pref_attention_private.jsonl",
        )
        candidates = part3._candidate_map(trials, attention, selection["score"], selection["k"])
        pair_jobs = part3._detection_pair_schedule(trials, candidates)
        judge_rows = _pair_judge(
            model,
            tokenizer,
            pair_jobs,
            selection["judge"],
            args.out / "s21_11_pref_judge_private.jsonl",
        )
        detections = part3._detections(
            trials,
            candidates,
            attention,
            pair_jobs,
            judge_rows,
            args.out / "s21_11_pref_detections_private.jsonl",
        )
        jobs = preference_run._schedule(trials, detections)
        jobs_by_segment = defaultdict(list)
        for job in jobs:
            jobs_by_segment[f"S11|{job['item_id']}"].append(job)
        segments = [f"S11|{trial['item_id']}" for trial in trials]
        trial_by_id = {trial["item_id"]: trial for trial in trials}
        s21_shard.release_dead_claims(
            args.out / "claims",
            s21_shard.completed_segments(args.out),
        )
        worker = partial(
            _run_segment,
            jobs_by_segment=jobs_by_segment,
            trial_by_id=trial_by_id,
            detections=detections,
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
        report = preference_run._report(trials, rows, detections)
        report["selection"] = selection
        report["metadata"] = {
            "code_commit": code_commit,
            "model": str(args.model),
            "gpu": "GPU1",
            "dtype": "bfloat16",
            "batch_size": 1,
            "judge_batch": "equal-length, batch <= 16, no padding",
            "attention_path": "explicit_attention",
            "W_star": 1,
            "prefix_share": True,
            "answer_heads": [list(value) for value in answer_heads],
            "logical_rows": len(rows),
            "actually_generated_rows": sum(
                row["attention_path"] != "explicit_attention_reuse_none"
                for row in rows
            ),
            "pair_schedule_rows": len(pair_jobs),
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "J1 pair judgments use equal-length batches without padding after the 8.1 audit.",
                "R-M1-r-auto rows without detections reuse the same-run none row.",
                "R-M*-auto and the DS condition are not run because M*=M1-r and DS-1 failed.",
            ],
        }
        s20.write_private_json(metrics_path, report)
        print(
            json.dumps(
                {
                    "merge": merged,
                    "QLR": report["QLR"],
                    "QFR": report["QFR"],
                    "AU2R_keep": report["AU2R_keep"],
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
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
