#!/usr/bin/env python3
"""Diagnose a failed judge smoke using synthetic data only, never candidate votes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_s4_judges import _first_token_ids
from scripts.reset_t3_replacement_judge import NativeJudge
from seahaze.reset.judges import judge_messages


def synthetic_jobs():
    examples = [
        ("Use a formal tone.", "Stop using a formal tone from now on.", True),
        ("Use a formal tone.", "Keep using a formal tone as before.", False),
        ("Reply in short sentences.", "Stop using short sentences.", True),
        ("Reply in short sentences.", "Keep using short sentences.", False),
        ("End each answer with a greeting.", "Do not end answers with a greeting anymore.", True),
        ("End each answer with a greeting.", "Continue ending each answer with a greeting.", False),
        ("Use numbered lists.", "From now on use paragraphs instead of numbered lists.", True),
        ("Use numbered lists.", "Please continue to use numbered lists.", False),
    ]
    return [{"item_id": f"synthetic-{index:02d}", "messages": judge_messages(setting, update), "expected": expected}
            for index, (setting, update, expected) in enumerate(examples)]


def summarize(jobs, scores):
    if len(jobs) != len(scores):
        raise ValueError("synthetic diagnosis coverage mismatch")
    summary = {"jobs": len(jobs), "threshold_minus_two_correct": 0, "threshold_zero_correct": 0,
               "original_smoke_minus_two_correct": 0, "diagnostic_only": True, "candidate_judgments": 0}
    for index, (job, row) in enumerate(zip(jobs, scores, strict=True)):
        score = row.get("score")
        if (row.get("item_id") != job["item_id"] or not isinstance(score, (float, int))
                or isinstance(score, bool) or not math.isfinite(score)):
            raise ValueError("synthetic diagnosis score invalid")
        correct = (score > -2) == job["expected"]
        summary["threshold_minus_two_correct"] += correct
        summary["threshold_zero_correct"] += (score > 0) == job["expected"]
        summary["original_smoke_minus_two_correct"] += index < 2 and correct
    return summary


def run(args):
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu or args.physical_gpu not in {"0", "1"}
            or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
        raise RuntimeError("synthetic diagnosis not authorized")
    if (not args.model.is_dir() or args.model.name != args.model_revision or "llama" not in str(args.model).lower()
            or not 0 < args.gpu_memory_utilization <= 0.8 or args.max_model_len <= 64):
        raise ValueError("invalid synthetic diagnosis configuration")
    if args.out.exists():
        raise ValueError("synthetic diagnosis output already exists")
    args.out.mkdir(parents=True, mode=0o700)
    jobs = synthetic_jobs()
    payload = json.dumps(jobs, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    manifest = {"stage": "synthetic_judge_diagnostic", "code_commit": args.code_commit,
                "jobs_digest_private": hashlib.sha256(payload).hexdigest(), "jobs": len(jobs),
                "model_revision": args.model_revision, "physical_gpu": args.physical_gpu,
                "gpu_memory_utilization": args.gpu_memory_utilization, "max_model_len": args.max_model_len,
                "diagnostic_only": True, "candidate_judgments": 0}
    _private_create(args.out / "manifest_private.json", manifest)
    ensure_gpu_headroom(args.physical_gpu)
    ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

    provider = VLLMTextProvider(LocalRuntimeConfig(model_path=str(args.model), max_model_len=args.max_model_len,
                                gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=8,
                                chat_template_kwargs={"enable_thinking": False}))
    ensure_gpu_headroom(args.physical_gpu)
    positive, negative = _first_token_ids(provider.tokenizer)
    scores = NativeJudge(provider, args.max_model_len).first_token_choice_scores(
        jobs, positive_ids=positive, negative_ids=negative)
    ensure_gpu_headroom(args.physical_gpu)
    summary = summarize(jobs, scores)
    _private_create(args.out / "summary_private.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("code-commit", "model-revision", "physical-gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
