#!/usr/bin/env python3
"""Resumable Qwen or Gemma judgment of every resolved P7 history event."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
from pathlib import Path

from scripts.reset_p7_core_build import file_digest
from scripts.reset_p7_core_finalize import read_rows, verify_generated
from scripts.reset_p7_generate_updates import ensure_preload_capacity, validate_candidate_summary
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_s4_judges import _first_token_ids
from seahaze.reset.core_p7_checks import JUDGE_PROMPT_FORMAT, judge_jobs
from seahaze.reset.history_p7 import rewrite_p7_history
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def validate_prejudge(core_dir, resolved):
    summary = json.loads((core_dir / "summary_private.json").read_text(encoding="utf-8"))
    name = summary.get("output_file")
    if (summary.get("stage") != "p7_prejudge_core" or summary.get("pass") is not True
            or summary.get("judge_and_base_rate_pending") is not True
            or not isinstance(name, str) or not re.fullmatch(r"prejudge_core_private\.\d{4}\.jsonl", name)):
        raise ValueError("P7 pre-judge core gate missing or failed")
    path = core_dir / name
    if summary.get("output_digest_private") != file_digest(path):
        raise ValueError("P7 pre-judge core digest mismatch")
    core = read_rows(path)
    original = {str(row["item_id"]): row for row in resolved}
    if len(original) != len(resolved) or len(core) != summary.get("selected_items"):
        raise ValueError("P7 pre-judge item coverage mismatch")
    ids = set()
    for item in core:
        item_id = str(item["item_id"])
        if item_id in ids or item_id not in original or rewrite_p7_history(original[item_id]) != item:
            raise ValueError("P7 pre-judge core differs from validated update output")
        ids.add(item_id)
    return core


def completed_judgments(directory, jobs):
    found = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected P7 judge checkpoint filename")
        index = int(match.group(1))
        if index >= len(jobs):
            raise ValueError("P7 judge checkpoint index out of range")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        score = row.get("score")
        if (row.get("item_id") != jobs[index]["item_id"] or not isinstance(score, (int, float))
                or isinstance(score, bool) or not math.isfinite(score)):
            raise ValueError("P7 judge checkpoint identity or score invalid")
        if index in found:
            raise ValueError("duplicate P7 judge checkpoint")
        found[index] = row
    return found


def judge_checkpoints(jobs, provider, directory, positive, negative, *, check_gpu):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    found = completed_judgments(directory, jobs)
    for index, job in enumerate(jobs):
        if index in found:
            continue
        check_gpu()
        rows = provider.first_token_choice_scores([job], positive_ids=positive, negative_ids=negative)
        if len(rows) != 1 or rows[0].get("item_id") != job["item_id"]:
            raise ValueError("P7 judge returned invalid coverage")
        row = rows[0]
        if (not isinstance(row.get("score"), (int, float)) or isinstance(row["score"], bool)
                or not math.isfinite(row["score"])):
            raise ValueError("P7 judge returned invalid score")
        for attempt in range(10_000):
            try:
                _private_create(directory / f"{index:06d}.{attempt:04d}.json", row)
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("P7 judge checkpoint attempts exhausted")
        found[index] = row
        if len(found) % 50 == 0 or len(found) == len(jobs):
            print(json.dumps({"phase": "p7_judge", "complete": len(found), "total": len(jobs)}), flush=True)
    verified = completed_judgments(directory, jobs)
    if len(verified) != len(jobs):
        raise ValueError("P7 judge checkpoint coverage incomplete")
    return [verified[index] for index in range(len(jobs))]


def run(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P7 local execution requires explicit authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("P7 judge visible GPU mismatch")
    if (args.model.name != args.model_revision or args.family not in args.model_revision.lower()
            or not 0 < args.gpu_memory_utilization <= 0.8 or args.max_model_len <= 64):
        raise ValueError("invalid P7 judge model or resource configuration")
    items = read_rows(args.items)
    validate_candidate_summary(args.items, args.candidate_summary, len(items))
    resolved, _, _ = verify_generated(args.items, items, args.update_dir)
    validate_prejudge(args.core_dir, resolved)
    jobs, _ = judge_jobs(resolved)
    manifest = {"run_id": args.run_id, "code_commit": args.code_commit, "family": args.family,
                "judge_prompt_format": JUDGE_PROMPT_FORMAT,
                "model_revision": args.model_revision, "events": len(jobs), "thinking": False,
                "temperature": 0, "max_new_tokens": 1, "backend": "vllm", "batch_items": 1,
                "physical_gpu": args.physical_gpu, "max_model_len": args.max_model_len,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "input_digests_private": [file_digest(path) for path in
                                          (args.items, args.candidate_summary, args.update_dir / "summary_private.json",
                                           args.core_dir / "summary_private.json")]}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 judge worker already running") from None
        manifest_path = args.out / "manifest_private.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("P7 judge manifest mismatch")
        else:
            _private_create(manifest_path, manifest)
        if (args.out / "summary_private.json").exists():
            raise ValueError("P7 judge run already completed; do not overwrite")
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        positive, negative = _first_token_ids(provider.tokenizer)
        rows = judge_checkpoints(jobs, provider, args.out / "rows_private", positive, negative,
                                 check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu))
        _private_create(args.out / "summary_private.json", {"stage": "p7_judge", "family": args.family,
                                                           "events": len(rows), "complete": True})
        print(json.dumps({"phase": "p7_judge_complete", "family": args.family, "events": len(rows)}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "candidate-summary", "update-dir", "core-dir", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("model-revision", "code-commit", "run-id"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--family", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
