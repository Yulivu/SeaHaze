#!/usr/bin/env python3
"""Resumable local P7 update generation; no core or judge gate is implied."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.core_p7_updates import collect_requests, resolve_items
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
from seahaze.reset.updates_p7 import generate_update


def ensure_preload_capacity(physical_gpu: str, utilization: float) -> None:
    query = subprocess.check_output(
        ["nvidia-smi", f"--id={physical_gpu}", "--query-gpu=memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True,
    )
    total, free = (int(value.strip()) for value in query.strip().split(","))
    if total <= 0 or free - total * utilization < total * 0.15:
        raise RuntimeError("P7 update allocation would violate GPU headroom")


def completed_updates(directory: Path, keys: list[tuple[str, str]]) -> dict:
    results = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected P7 update checkpoint filename")
        index = int(match.group(1))
        if index >= len(keys):
            raise ValueError("P7 update checkpoint index out of range")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if record.get("key_private") != list(keys[index]) or not isinstance(record.get("result_private"), dict):
            raise ValueError("P7 update checkpoint provenance mismatch")
        if keys[index] in results:
            raise ValueError("duplicate P7 update checkpoint")
        results[keys[index]] = record["result_private"]
    return results


def validate_candidate_summary(items_path: Path, summary_path: Path, item_count: int) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary.get("stage") != "p7_candidate_pool" or summary.get("pass") is not True
            or summary.get("candidate_file") != items_path.name or summary.get("candidate_items") != item_count
            or not isinstance(summary.get("per_cell"), int) or summary["per_cell"] < 250
            or summary.get("candidate_shortfalls") != {}
            or summary.get("candidate_digest_private") != hashlib.sha256(items_path.read_bytes()).hexdigest()):
        raise ValueError("P7 candidate pool gate failed or does not match input")


def generate_checkpoints(items, provider, directory, *, max_attempts, seed, check_gpu):
    """Fill only missing event checkpoints; incomplete files are preserved."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    requests = collect_requests(items)
    keys = sorted(requests)
    results = completed_updates(directory, keys)
    for index, key in enumerate(keys):
        if key in results:
            continue
        check_gpu()
        result = generate_update(provider, requests[key], max_attempts=max_attempts, seed=seed + 100 * index)
        for attempt in range(10_000):
            try:
                _private_create(directory / f"{index:06d}.{attempt:04d}.json",
                                {"key_private": list(key), "result_private": result})
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("P7 update checkpoint attempts exhausted")
        results[key] = result
        print(json.dumps({"phase": "p7_update", "complete": len(results), "total": len(keys)}), flush=True)
    verified = completed_updates(directory, keys)
    return resolve_items(items, requests, verified)


def run(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("local execution requires explicit authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("visible GPU mismatch")
    if (args.model.name != args.model_revision or not 0 < args.gpu_memory_utilization <= 0.8
            or args.max_model_len <= 64 or args.max_attempts < 1):
        raise ValueError("invalid P7 model or resource configuration")
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not items:
        raise ValueError("empty P7 candidate set")
    validate_candidate_summary(args.items, args.candidate_summary, len(items))
    requests = collect_requests(items)
    manifest = {
        "run_id": args.run_id, "code_commit": args.code_commit, "model_revision": args.model_revision,
        "items_digest_private": hashlib.sha256(raw).hexdigest(), "items": len(items),
        "updates": len(requests), "max_attempts": args.max_attempts, "seed": args.seed,
        "max_new_tokens": 64, "thinking": False, "temperature": 0, "backend": "vllm", "batch_items": 1,
        "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
        "physical_gpu": args.physical_gpu,
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 update worker already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("P7 update manifest mismatch")
        else:
            _private_create(path, manifest)
        if (args.out / "summary_private.json").exists():
            raise ValueError("P7 update run already finalized; do not overwrite")
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        output, summary = generate_checkpoints(
            items, provider, args.out / "updates_private", max_attempts=args.max_attempts, seed=args.seed,
            check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu),
        )
        for attempt in range(10_000):
            output_path = args.out / f"generated_private.{attempt:04d}.jsonl"
            try:
                with output_path.open("x", encoding="utf-8") as handle:
                    os.chmod(output_path, 0o600)
                    for item in output:
                        handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("P7 generated file attempts exhausted")
        _private_create(args.out / "summary_private.json", {**summary, "output_file": output_path.name})
        print(json.dumps({"phase": "p7_updates_complete", **summary}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "candidate-summary", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("model-revision", "code-commit", "run-id"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
