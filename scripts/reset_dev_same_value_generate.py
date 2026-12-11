#!/usr/bin/env python3
"""Generate held same-value replacements without rebuilding histories."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from scripts.reset_dev_repair_generate import check_attempt_limit, fill, load_attempts
from scripts.reset_dev_same_value_prepare import prepare
from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.p12_unique import native_generate, native_prompt_ids
from seahaze.reset.updates import update_prompt
from seahaze.reset.updates_p7 import retry_prompt


def prompt_for_attempt(item, previous):
    if not previous:
        return update_prompt(item)
    prompt = retry_prompt(item, previous[-1]["failure_reason"], prior_text=previous[-1]["text_private"])
    variants = ("Write a fresh, concise alternative that satisfies every constraint.",
                "Use a different natural sentence while satisfying every constraint.",
                "Try another wording; preserve the requested change and every constraint.")
    prompt[-1]["content"] += "\n" + variants[(len(previous) - 1) % len(variants)]
    return prompt


def load_requests(args):
    saved = json.loads(args.same_prepared.read_text(encoding="utf-8"))
    if not isinstance(saved.get("code_commit"), str):
        raise ValueError("same-value preparation commit missing")
    replay = prepare(args.prepared, args.original, args.v1, args.v2, args.phrase_table, args.phrase_manifest,
                     code_commit=saved["code_commit"])
    if saved != replay or len(saved["requests_private"]) != 37:
        raise ValueError("same-value preparation replay mismatch")
    return saved["requests_private"]


def run(args):
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu or args.physical_gpu not in {"0", "1"}
            or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
        raise RuntimeError("same-value generation not authorized")
    if (not args.model.is_dir() or args.model.name != args.model_revision or "qwen" not in str(args.model).lower()
            or not 0 < args.gpu_memory_utilization <= 0.8 or args.max_model_len <= 64
            or not 1 <= args.batch_items <= 32):
        raise ValueError("invalid same-value resource configuration")
    requests = load_requests(args)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = {"stage": "dev_same_value_generated_candidates", "code_commit": args.code_commit,
                "prepared_digest_private": hashlib.sha256(args.same_prepared.read_bytes()).hexdigest(),
                "model_revision": args.model_revision, "requests": len(requests), "physical_gpu": args.physical_gpu,
                "gpu_memory_utilization": args.gpu_memory_utilization, "max_model_len": args.max_model_len,
                "batch_items": args.batch_items, "thinking": False, "temperature": 0, "max_new_tokens": 64,
                "template_input": "native_token_ids", "retry_prompt_variants": 3,
                "histories_rebuilt": 0, "judges_complete": False}
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("same-value generation already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("same-value generation manifest mismatch")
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
            raise ValueError("same-value prompt exceeds context")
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
            raise RuntimeError("same-value synthetic model smoke failed")
        complete = fill(requests, provider, attempts, batch_items=args.batch_items,
                        check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu), prompt_builder=prompt_for_attempt)
        print(json.dumps({"complete": complete, "judges_complete": 0, "reconstructed": 0}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("same-prepared", "prepared", "original", "v1", "v2", "phrase-table", "phrase-manifest",
                 "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("code-commit", "model-revision", "physical-gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--batch-items", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
