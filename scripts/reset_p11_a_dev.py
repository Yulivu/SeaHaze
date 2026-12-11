#!/usr/bin/env python3
"""Run P11 A's paired none/latest evaluation with resumable private records."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.runner import (
    LocalRuntimeConfig,
    VLLMTextProvider,
    expand_behavior_jobs,
    result_row,
)

CONDITIONS = ("none", "latest")


def ensure_gpu_headroom(physical_gpu: str) -> None:
    result = subprocess.check_output(
        ["nvidia-smi", f"--id={physical_gpu}", "--query-gpu=memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True,
    )
    total, free = (int(value.strip()) for value in result.strip().split(","))
    if total <= 0 or free / total < 0.15:
        raise RuntimeError("GPU memory headroom below 15 percent")


def ensure_preload_capacity(physical_gpu: str, utilization: float) -> None:
    result = subprocess.check_output(
        ["nvidia-smi", f"--id={physical_gpu}", "--query-gpu=memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True,
    )
    total, free = (int(value.strip()) for value in result.strip().split(","))
    if total <= 0 or not 0 < utilization <= 0.80 or free - total * utilization < total * 0.15:
        raise RuntimeError("P11 model allocation would violate GPU headroom")


def _private_create(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        os.chmod(path, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def validate_items(items: list[dict]) -> None:
    if not items:
        raise ValueError("empty item set")
    ids = [str(item["item_id"]) for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item IDs")
    if any(not item.get("messages") or item["messages"][0].get("role") != "system" for item in items):
        raise ValueError("each item must begin with its role-card system message")


def completed_pairs(rows_dir: Path, items: list[dict]) -> dict[int, dict]:
    """Read complete atomic pairs; retain interrupted files without reusing them."""
    completed = {}
    for path in sorted(rows_dir.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected file in private pair directory")
        index = int(match.group(1))
        if index >= len(items):
            raise ValueError("pair index outside item set")
        try:
            pair = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue  # Preserve an interrupted write; create a new attempt instead.
        if pair.get("item_id") != items[index]["item_id"]:
            raise ValueError("pair item mismatch")
        rows = pair.get("rows")
        if not isinstance(rows, list) or [r.get("condition") for r in rows] != list(CONDITIONS):
            raise ValueError("invalid paired conditions")
        if any(r.get("item_id") != pair["item_id"] for r in rows):
            raise ValueError("paired response item mismatch")
        if index in completed:
            raise ValueError("duplicate completed pair")
        completed[index] = pair
    return completed


def save_pair(rows_dir: Path, index: int, pair: dict) -> None:
    for attempt in range(10_000):
        path = rows_dir / f"{index:06d}.{attempt:04d}.json"
        try:
            _private_create(path, pair)
            return
        except FileExistsError:
            continue
    raise RuntimeError("exhausted private pair attempt filenames")


def run(args: argparse.Namespace) -> int:
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("local model execution requires explicit authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("visible GPU does not match the requested physical GPU")
    if args.max_new_tokens != 64 or not 0 < args.gpu_memory_utilization <= 0.80:
        raise ValueError("P11 requires 64 output tokens and at least 20% model allocation headroom")
    if args.batch_items <= 0 or args.max_num_seqs <= 0 or args.max_model_len <= 64:
        raise ValueError("invalid batch, sequence, or context limit")
    items_bytes = args.items.read_bytes()
    items = [json.loads(line) for line in items_bytes.splitlines() if line.strip()]
    validate_items(items)
    require_resolved_histories(items)
    if len(items) != args.expected_items:
        raise ValueError("item count differs from expected coverage")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "pairs_private"
    rows_dir.mkdir(exist_ok=True, mode=0o700)
    manifest = {
        "run_id": args.run_id,
        "model_repo": args.model_repo,
        "model_revision": args.model_revision,
        "model_path": str(args.model),
        "code_commit": args.code_commit,
        "items_digest_private": hashlib.sha256(items_bytes).hexdigest(),
        "items": len(items),
        "conditions": list(CONDITIONS),
        "backend": "vllm",
        "thinking": False,
        "temperature": 0,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "batch_items": args.batch_items,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "physical_gpu": args.physical_gpu,
    }
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("this P11 run already has a worker") from None
        manifest_path = args.out / "manifest_private.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("run configuration differs from existing manifest")
        else:
            _private_create(manifest_path, manifest)
        completed = completed_pairs(rows_dir, items)
        if len(completed) == len(items):
            print(json.dumps({"phase": "complete", "items": len(items)}), flush=True)
            return 0
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        smoke = provider.generate([{"item_id": "synthetic-smoke", "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Reply with the word hello."},
        ]}], max_new_tokens=64)
        if len(smoke) != 1 or not smoke[0].text.strip() or smoke[0].output_tokens > 64:
            raise RuntimeError("synthetic backend smoke failed")
        print(json.dumps({"phase": "synthetic_smoke_passed"}), flush=True)
        pending = [i for i in range(len(items)) if i not in completed]
        for start in range(0, len(pending), args.batch_items):
            ensure_gpu_headroom(args.physical_gpu)
            indices = pending[start:start + args.batch_items]
            jobs = expand_behavior_jobs([items[i] for i in indices], CONDITIONS)
            responses = provider.generate(jobs, max_new_tokens=args.max_new_tokens)
            if len(responses) != len(jobs):
                raise ValueError("backend returned incomplete batch")
            for offset, index in enumerate(indices):
                rows = []
                pair_jobs = jobs[2 * offset:2 * offset + 2]
                pair_responses = responses[2 * offset:2 * offset + 2]
                for job, response in zip(pair_jobs, pair_responses, strict=True):
                    row = result_row(job, response)
                    row.pop("messages", None)
                    rows.append(row)
                save_pair(rows_dir, index, {"item_id": items[index]["item_id"], "rows": rows})
                completed[index] = True
            print(json.dumps({"phase": "capture", "complete_pairs": len(completed), "items": len(items)}), flush=True)
        if len(completed_pairs(rows_dir, items)) != len(items):
            raise ValueError("final paired coverage mismatch")
        print(json.dumps({"phase": "complete", "items": len(items)}), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--expected-items", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--batch-items", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
