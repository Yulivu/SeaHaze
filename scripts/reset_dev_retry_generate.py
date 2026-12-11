#!/usr/bin/env python3
"""Correct deterministic retries for pending dev events in new private shards."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from scripts.reset_dev_repair_generate import check_attempt_limit, fill, load_attempts, replay_preparation
from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.p12_unique import native_generate
from seahaze.reset.updates_p7 import retry_prompt


def pending_requests(requests, shard_rows, *, expected, expected_blocked):
    if len(shard_rows) != 2:
        raise ValueError("retry source shard coverage mismatch")
    pending = []
    blocked = 0
    for index, request in enumerate(requests):
        rows = [row for (i, _), row in sorted(shard_rows[index % 2].items()) if i == index // 2]
        if any(row["failure_reason"] is None for row in rows):
            continue
        if not rows or not rows[-1]["failure_reason"]:
            raise ValueError("retry source has no recorded failure")
        failures = [row["failure_reason"] for row in rows]
        if any(failures[i:i + 3] == [reason] * 3 for i, reason in enumerate(failures[:-2])):
            blocked += 1
            continue
        if len(failures) >= 10:
            raise ValueError("retry source attempt limit reached")
        pending.append({**request, "prior_failures": failures})
    if len(pending) != expected or blocked != expected_blocked:
        raise ValueError("retry pending coverage mismatch")
    return pending


def load_pending(args):
    requests = replay_preparation(args.prepared, args.original, args.v1, args.v2)
    digest = hashlib.sha256(args.prepared.read_bytes()).hexdigest()
    rows = []
    for index, directory in enumerate((args.shard0, args.shard1)):
        manifest = json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
        if (manifest.get("stage") != "dev_repair_generated_candidates" or manifest.get("shard") != index
                or manifest.get("prepared_digest_private") != digest or manifest.get("requests") != 106
                or manifest.get("thinking") is not False or manifest.get("temperature") != 0
                or manifest.get("max_new_tokens") != 64 or manifest.get("template_input") != "native_token_ids"):
            raise ValueError("retry source shard provenance mismatch")
        rows.append(load_attempts(directory / "attempts_private", requests[index::2]))
    pending = pending_requests(requests, rows, expected=5, expected_blocked=7)
    history = [[{"index": i, "attempt": a, **row} for (i, a), row in sorted(group.items())] for group in rows]
    history_digest = hashlib.sha256(json.dumps(history, ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode()).hexdigest()
    return pending, history_digest


def revised_prompt(item, previous, prior_reason):
    reason = previous[-1]["failure_reason"] if previous else prior_reason
    prompt = retry_prompt(item, reason)
    variants = ("Write a fresh, concise alternative that satisfies every constraint.",
                "Use a different natural sentence while satisfying every constraint.",
                "Try another wording; preserve the requested change and every constraint.")
    prompt[-1]["content"] += "\n" + variants[len(previous) % len(variants)]
    return prompt


def run(args):
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu or args.physical_gpu not in {"0", "1"}
            or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
        raise RuntimeError("repair retry execution not authorized")
    if (args.shard != int(args.physical_gpu) or not args.model.is_dir() or args.model.name != args.model_revision
            or "qwen" not in str(args.model).lower() or not 0 < args.gpu_memory_utilization <= 0.8
            or args.max_model_len <= 64 or not 1 <= args.batch_items <= 32):
        raise ValueError("invalid repair retry configuration")
    pending, history_digest = load_pending(args)
    requests = pending[args.shard::2]
    if len(requests) != (3 if args.shard == 0 else 2):
        raise ValueError("repair retry shard coverage mismatch")
    target = args.out.resolve()
    for source in (args.shard0.resolve(), args.shard1.resolve()):
        if target == source or target in source.parents or source in target.parents:
            raise ValueError("repair retry output overlaps original checkpoints")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = {"stage": "dev_repair_corrected_retry_candidates", "code_commit": args.code_commit,
                "prepared_digest_private": hashlib.sha256(args.prepared.read_bytes()).hexdigest(),
                "previous_attempts_digest_private": history_digest, "model_revision": args.model_revision,
                "shard": args.shard, "requests": len(requests), "physical_gpu": args.physical_gpu,
                "gpu_memory_utilization": args.gpu_memory_utilization, "max_model_len": args.max_model_len,
                "batch_items": args.batch_items, "thinking": False, "temperature": 0, "max_new_tokens": 64,
                "template_input": "native_token_ids", "retry_prompt_variants": 3,
                "stopped_events_excluded": 7, "prior_failures_preserved": True,
                "original_checkpoint_writes": 0, "judges_complete": False}
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("repair retry shard already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("repair retry manifest mismatch")
        else:
            _private_create(path, manifest)
        directory = args.out / "attempts_private"
        directory.mkdir(exist_ok=True, mode=0o700)
        saved = load_attempts(directory, requests)
        priors = {index: request["prior_failures"] for index, request in enumerate(requests)}
        check_attempt_limit(saved, requests, max_attempts=10, prior_failures=priors)
        if all(any(i == index and row["failure_reason"] is None for (i, _), row in saved.items())
               for index in range(len(requests))):
            print(json.dumps({"complete": len(requests), "judges_complete": 0, "reconstructed": 0}))
            return
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch_items,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        smoke = native_generate(provider, [{"messages": [{"role": "user", "content": "Say hello."}]}])
        if (len(smoke) != 1 or not isinstance(smoke[0].get("text"), str) or not smoke[0]["text"].strip()
                or type(smoke[0].get("output_tokens")) is not int or not 0 < smoke[0]["output_tokens"] <= 64):
            raise RuntimeError("repair retry synthetic model smoke failed")
        reasons = {id(request["item_private"]): request["prior_failures"][-1] for request in requests}

        def builder(item, previous):
            return revised_prompt(item, previous, reasons[id(item)])

        complete = fill(requests, provider, directory, batch_items=args.batch_items,
                        check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu), prompt_builder=builder,
                        prior_failures=priors)
        print(json.dumps({"complete": complete, "judges_complete": 0, "reconstructed": 0}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("prepared", "original", "v1", "v2", "shard0", "shard1", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("code-commit", "model-revision", "physical-gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--batch-items", type=int, default=6)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
