#!/usr/bin/env python3
"""Prepare P7 dev ledgers under the 64-token, no-thinking protocol."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom, validate_items
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.ledger import build_ledgers_batched, ledger_prompt, parse_ledger_update
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def completed_ledgers(directory: Path, items: list[dict]) -> dict[int, dict]:
    completed = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected ledger filename")
        index = int(match.group(1))
        if index >= len(items):
            raise ValueError("ledger index outside item set")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        ledger = record.get("ledger")
        if record.get("item_id") != items[index]["item_id"] or not isinstance(ledger, dict):
            raise ValueError("invalid ledger record")
        if not isinstance(ledger.get("ledger"), list):
            raise ValueError("invalid ledger entries")
        if index in completed:
            raise ValueError("duplicate completed ledger")
        completed[index] = record
    return completed


def save_ledger(directory: Path, index: int, record: dict) -> None:
    for attempt in range(10_000):
        try:
            _private_create(directory / f"{index:06d}.{attempt:04d}.json", record)
            return
        except FileExistsError:
            continue
    raise RuntimeError("exhausted ledger attempt filenames")


def run(args: argparse.Namespace) -> int:
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("local execution requires explicit authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("visible GPU mismatch")
    if not 0 < args.gpu_memory_utilization <= 0.80 or args.max_model_len <= 64:
        raise ValueError("invalid resource configuration")
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    validate_items(items)
    require_resolved_histories(items)
    if len(items) != args.expected_items:
        raise ValueError("unexpected item coverage")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = args.out / "ledgers_private"
    directory.mkdir(exist_ok=True, mode=0o700)
    manifest = {
        "run_id": args.run_id, "code_commit": args.code_commit,
        "model": str(args.model), "model_revision": args.model_revision,
        "items_digest_private": hashlib.sha256(raw).hexdigest(), "items": len(items),
        "backend": "vllm", "temperature": 0, "thinking": False,
        "max_new_tokens": 64, "batch_items": 1, "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization, "physical_gpu": args.physical_gpu,
    }
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("ledger worker already running") from None
        manifest_path = args.out / "manifest_private.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("ledger manifest mismatch")
        else:
            _private_create(manifest_path, manifest)
        completed = completed_ledgers(directory, items)
        if len(completed) == len(items):
            return 0
        ensure_gpu_headroom(args.physical_gpu)
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        smoke = provider.generate([{
            "item_id": "synthetic-smoke", "messages": ledger_prompt([], "Hello there."),
        }], max_new_tokens=64)
        if len(smoke) != 1 or not smoke[0].text.strip() or smoke[0].output_tokens > 64:
            raise RuntimeError("ledger backend smoke failed")
        parse_ledger_update(smoke[0].text)
        print(json.dumps({"phase": "synthetic_smoke_passed"}), flush=True)
        for index, item in enumerate(items):
            if index in completed:
                continue
            ensure_gpu_headroom(args.physical_gpu)
            result = build_ledgers_batched(
                provider, {item["item_id"]: item["messages"][:-1]}, max_new_tokens=64,
            )[item["item_id"]]
            save_ledger(directory, index, {"item_id": item["item_id"], "ledger": result})
            completed[index] = True
            print(json.dumps({"phase": "ledger", "completed": len(completed), "items": len(items),
                              "calls": result["calls"], "parse_failures": result["failures"]}), flush=True)
        if len(completed_ledgers(directory, items)) != len(items):
            raise ValueError("ledger coverage mismatch")
        print(json.dumps({"phase": "complete", "items": len(items)}), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--expected-items", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
