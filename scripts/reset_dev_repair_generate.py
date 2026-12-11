#!/usr/bin/env python3
"""Generate one disjoint shard of dev repair updates; never rebuild histories."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.reset_p7_eight_main import select_items
from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.dev_repair_preparation import prepare_dev_repair
from seahaze.reset.p12_unique import native_generate, native_prompt_ids
from seahaze.reset.updates import update_failure_reason, update_prompt, validate_update
from seahaze.reset.updates_p7 import retry_prompt


def replay_preparation(path, original, v1, v2):
    prepared = json.loads(path.read_text(encoding="utf-8"))
    raw = [source.read_bytes() for source in (original, v1, v2)]
    if (prepared.get("stage") != "dev_repair_prepared"
            or prepared.get("input_digests_private") != [hashlib.sha256(data).hexdigest() for data in raw]):
        raise ValueError("repair preparation provenance mismatch")
    source, old, current = ([json.loads(line) for line in data.splitlines() if line.strip()] for data in raw)
    if (len(source), len(old), len(current)) != (1206, 489, 489):
        raise ValueError("repair source coverage mismatch")
    expected = prepare_dev_repair(source, old, current, select_items(current, 395), expected_keys=249,
                                   expected_same=37)
    actual = {k: v for k, v in prepared.items() if k not in {"stage", "code_commit", "input_digests_private"}}
    if actual != expected or len(expected["requests_private"]) != 212:
        raise ValueError("repair preparation replay mismatch")
    return expected["requests_private"]


def failure(item, text):
    if "[[GENERATE_" in text:
        return "placeholder"
    validation = validate_update(item, text)
    return None if validation["valid"] else update_failure_reason(validation)


def load_attempts(directory, requests):
    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected repair checkpoint filename")
        index, attempt = int(match[1]), int(match[2])
        if index >= len(requests):
            raise ValueError("repair checkpoint index out of bounds")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if (row.get("request_id") != requests[index]["request_id"] or row.get("attempt") != attempt
                or not isinstance(row.get("text_private"), str) or type(row.get("output_tokens")) is not int
                or not 0 <= row["output_tokens"] <= 64
                or row.get("failure_reason") != failure(requests[index]["item_private"], row["text_private"])):
            raise ValueError("repair checkpoint validation mismatch")
        if (index, attempt) in rows:
            raise ValueError("duplicate complete repair checkpoint")
        rows[index, attempt] = row
    for index in range(len(requests)):
        attempts = [attempt for i, attempt in sorted(rows) if i == index]
        if (attempts != list(range(len(attempts)))
                or any(rows[index, attempt]["failure_reason"] is None for attempt in attempts[:-1])):
            raise ValueError("repair checkpoint attempt sequence invalid")
    return rows


def save_attempt(directory, index, attempt, row):
    for serial in range(10000):
        try:
            _private_create(directory / f"{index:06d}.{attempt:04d}.{serial:04d}.json", row)
            return
        except FileExistsError:
            continue
    raise RuntimeError("repair checkpoint filenames exhausted")


def check_attempt_limit(saved, requests, *, max_attempts, prior_failures=None):
    prior_failures = prior_failures or {}
    for index in range(len(requests)):
        previous = [saved[index, attempt] for attempt in range(max_attempts) if (index, attempt) in saved]
        prior = prior_failures.get(index, [])
        if not isinstance(prior, list) or any(not isinstance(reason, str) or not reason for reason in prior):
            raise ValueError("invalid prior repair failures")
        reasons = prior + [row["failure_reason"] for row in previous]
        if any(reason is not None and reasons[i:i + 3] == [reason] * 3
               for i, reason in enumerate(reasons[:-2])):
            raise RuntimeError("repair update stopped after three identical failures")
        if len(reasons) > max_attempts:
            raise RuntimeError("repair update attempts exhausted")
        if previous and previous[-1]["failure_reason"] is None:
            continue
        if len(reasons) >= max_attempts:
            raise RuntimeError("repair update attempts exhausted")


def fill(requests, provider, directory, *, batch_items, check_gpu, max_attempts=10, prompt_builder=None,
         prior_failures=None):
    if batch_items < 1 or max_attempts < 3:
        raise ValueError("invalid repair batch or attempt limit")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    saved = load_attempts(directory, requests)
    while True:
        check_attempt_limit(saved, requests, max_attempts=max_attempts, prior_failures=prior_failures)
        pending = []
        for index, request in enumerate(requests):
            previous = [saved[index, attempt] for attempt in range(max_attempts) if (index, attempt) in saved]
            if previous and previous[-1]["failure_reason"] is None:
                continue
            if prompt_builder is not None:
                prompt = prompt_builder(request["item_private"], previous)
            else:
                prompt = (update_prompt(request["item_private"]) if not previous else
                          retry_prompt(request["item_private"], previous[-1]["failure_reason"],
                                       prior_text=previous[-1]["text_private"]))
            if len(native_prompt_ids(provider.tokenizer, prompt)) + 64 > provider.config.max_model_len:
                raise ValueError("repair generation prompt exceeds context")
            pending.append((index, len(previous), prompt))
        if not pending:
            break
        for start in range(0, len(pending), batch_items):
            batch = pending[start:start + batch_items]
            check_gpu()
            outputs = native_generate(provider, [{"messages": prompt} for _, _, prompt in batch])
            if len(outputs) != len(batch):
                raise ValueError("repair generation batch coverage mismatch")
            check_gpu()
            for (index, attempt, _), output in zip(batch, outputs, strict=True):
                if (not isinstance(output.get("text"), str) or type(output.get("output_tokens")) is not int
                        or not 0 <= output["output_tokens"] <= 64):
                    raise ValueError("invalid repair model output")
                text = output["text"].strip()
                row = {"request_id": requests[index]["request_id"], "attempt": attempt, "text_private": text,
                       "output_tokens": output["output_tokens"],
                       "failure_reason": failure(requests[index]["item_private"], text)}
                save_attempt(directory, index, attempt, row)
                saved[index, attempt] = row
            print(json.dumps({"phase": "repair_generation_batch", "attempts_saved": len(saved),
                              "shard_requests": len(requests)}), flush=True)
            check_attempt_limit(saved, requests, max_attempts=max_attempts, prior_failures=prior_failures)
    verified = load_attempts(directory, requests)
    if any(not any(i == index and row["failure_reason"] is None for (i, _), row in verified.items())
           for index in range(len(requests))):
        raise ValueError("repair generation checkpoint coverage incomplete")
    return len(requests)


def run(args):
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or args.physical_gpu not in {"0", "1"} or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu):
        raise RuntimeError("repair generation not authorized")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise RuntimeError("repair generation requires offline model access")
    if (args.shard != int(args.physical_gpu) or args.model.name != args.model_revision
            or not args.model.is_dir() or "qwen" not in str(args.model).lower()
            or not 0 < args.gpu_memory_utilization <= 0.8
            or args.max_model_len <= 64 or not 1 <= args.batch_items <= 32):
        raise ValueError("invalid repair generation resource configuration")
    all_requests = replay_preparation(args.prepared, args.original, args.v1, args.v2)
    requests = all_requests[args.shard::2]
    if len(requests) != 106:
        raise ValueError("repair shard coverage mismatch")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = {"stage": "dev_repair_generated_candidates", "code_commit": args.code_commit,
                "prepared_digest_private": hashlib.sha256(args.prepared.read_bytes()).hexdigest(),
                "model_revision": args.model_revision, "shard": args.shard, "requests": len(requests),
                "physical_gpu": args.physical_gpu, "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len, "batch_items": args.batch_items,
                "thinking": False, "temperature": 0, "max_new_tokens": 64, "template_input": "native_token_ids"}
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("repair shard already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("repair shard manifest mismatch")
        else:
            _private_create(path, manifest)
        attempts = args.out / "attempts_private"
        attempts.mkdir(exist_ok=True, mode=0o700)
        rows = load_attempts(attempts, requests)
        check_attempt_limit(rows, requests, max_attempts=10)
        if all(any(i == index and row["failure_reason"] is None for (i, _), row in rows.items())
               for index in range(len(requests))):
            print(json.dumps({"complete": len(requests), "judges_complete": 0, "reconstructed": 0}))
            return
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        if any(len(native_prompt_ids(tokenizer, update_prompt(request["item_private"]))) + 64 > args.max_model_len
               for request in requests):
            raise ValueError("repair generation prompt exceeds context")
        del tokenizer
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
            raise RuntimeError("repair synthetic model smoke failed")
        ensure_gpu_headroom(args.physical_gpu)
        complete = fill(requests, provider, attempts, batch_items=args.batch_items,
                        check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu))
        print(json.dumps({"complete": complete, "judges_complete": 0, "reconstructed": 0}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("prepared", "original", "v1", "v2", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("code-commit", "model-revision", "physical-gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--batch-items", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
