#!/usr/bin/env python3
"""Checkpoint native-template generation for prepared T3 replacement updates."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.p12_unique import native_generate, native_prompt_ids
from seahaze.reset.t3_replacement import prepare_replacements, resolve_replacements
from seahaze.reset.updates import update_failure_reason, update_prompt, validate_update
from seahaze.reset.updates_p7 import retry_prompt


def verify_preparation(directory, v1_path, v2_path, phrase_path):
    manifest = json.loads((directory / "manifest_private.json").read_text())
    raw = [path.read_bytes() for path in (v1_path, v2_path, phrase_path)]
    if (manifest.get("stage") != "t3_replacement_prepared" or manifest.get("eligible_for_merge") is not False
            or manifest.get("input_digests_private") != [hashlib.sha256(value).hexdigest() for value in raw]):
        raise ValueError("T3 preparation provenance mismatch")
    v1, v2 = ([json.loads(line) for line in blob.splitlines() if line.strip()] for blob in raw[:2])
    candidates, jobs = prepare_replacements(v1, v2, json.loads(raw[2]), expected=20)
    if (json.loads((directory / "candidates_private.json").read_text()) != {"items": candidates}
            or json.loads((directory / "update_jobs_private.json").read_text()) != {"jobs": jobs}
            or len(jobs) != manifest.get("update_generation_jobs")):
        raise ValueError("T3 preparation replay mismatch")
    return candidates, jobs


def checkpoints(directory, jobs, candidates):
    by_id = {item["item_id"]: item for item in candidates}
    indexed = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{4})\.(\d{4})\.json", path.name)
        if not match or int(match[1]) >= len(jobs):
            raise ValueError("unexpected T3 checkpoint")
        index, attempt = int(match[1]), int(match[2])
        try:
            row = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        item_id = jobs[index]["item_id"]
        if (row.get("item_id") != item_id or row.get("attempt") != attempt
                or not isinstance(row.get("text_private"), str)
                or type(row.get("output_tokens")) is not int or not 0 <= row["output_tokens"] <= 64):
            raise ValueError("T3 checkpoint mismatch")
        validation = validate_update(by_id[item_id], row["text_private"])
        reason = None if validation["valid"] else update_failure_reason(validation)
        if row.get("failure_reason") != reason or (index, attempt) in indexed:
            raise ValueError("T3 checkpoint validation mismatch")
        indexed[index, attempt] = row
    for index in range(len(jobs)):
        attempts = [attempt for i, attempt in sorted(indexed) if i == index]
        if attempts != list(range(len(attempts))):
            raise ValueError("T3 checkpoint attempt gap")
        if any(indexed[index, i]["failure_reason"] is None for i in attempts[:-1]):
            raise ValueError("T3 checkpoint after success")
    return indexed


def generate_checkpoints(candidates, jobs, provider, directory, *, check_gpu, max_attempts=10):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    by_id = {item["item_id"]: item for item in candidates}
    if len(by_id) != len(candidates) or len({job["item_id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate T3 identity")
    saved = checkpoints(directory, jobs, candidates)
    generated = {}
    for index, job in enumerate(jobs):
        item = by_id[job["item_id"]]
        for attempt in range(max_attempts):
            previous = [saved[index, n] for n in range(attempt) if (index, n) in saved]
            if len(previous) >= 3 and len({row["failure_reason"] for row in previous[-3:]}) == 1:
                raise RuntimeError("T3 update stopped after three identical failures")
            if (index, attempt) not in saved:
                prompt = (update_prompt(item) if not previous else
                          retry_prompt(item, previous[-1]["failure_reason"], prior_text=previous[-1]["text_private"]))
                if len(native_prompt_ids(provider.tokenizer, prompt)) + 64 > provider.config.max_model_len:
                    raise ValueError("T3 update prompt exceeds context")
                check_gpu()
                outputs = native_generate(provider, [{"messages": prompt}])
                if (len(outputs) != 1 or not isinstance(outputs[0].get("text"), str)
                        or type(outputs[0].get("output_tokens")) is not int
                        or not 0 <= outputs[0]["output_tokens"] <= 64):
                    raise ValueError("invalid T3 model output")
                text = outputs[0]["text"].strip()
                validation = validate_update(item, text)
                row = {"item_id": job["item_id"], "attempt": attempt, "text_private": text,
                       "output_tokens": outputs[0]["output_tokens"],
                       "failure_reason": None if validation["valid"] else update_failure_reason(validation)}
                _private_create(directory / f"{index:04d}.{attempt:04d}.json", row)
                saved[index, attempt] = row
                check_gpu()
            result = saved[index, attempt]
            if result["failure_reason"] is None:
                generated[job["item_id"]] = result["text_private"]
                break
        else:
            raise RuntimeError("T3 update attempts exhausted")
    return resolve_replacements(candidates, generated)


def run(args):
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu or args.physical_gpu not in {"0", "1"}):
        raise RuntimeError("T3 execution not authorized")
    if (args.model.name != args.model_revision or "qwen" not in str(args.model).lower()
            or not 0 < args.gpu_memory_utilization <= 0.8 or args.max_model_len <= 64):
        raise ValueError("invalid T3 resource configuration")
    candidates, jobs = verify_preparation(args.prepared, args.v1, args.v2, args.phrase_table)
    prep_digest = hashlib.sha256((args.prepared / "manifest_private.json").read_bytes()).hexdigest()
    manifest = {"stage": "t3_update_generation", "code_commit": args.code_commit,
                "prepared_digest_private": prep_digest,
                "model_revision": args.model_revision, "jobs": len(jobs), "physical_gpu": args.physical_gpu,
                "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
                "template_input": "native_token_ids", "thinking": False, "temperature": 0, "max_new_tokens": 64}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("T3 update worker already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError("T3 update manifest mismatch")
        else:
            _private_create(path, manifest)
        if (args.out / "resolved_private.json").exists():
            raise ValueError("T3 generation already finalized")
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        resolved = generate_checkpoints(candidates, jobs, provider, args.out / "attempts_private",
                                        check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu))
        _private_create(args.out / "resolved_private.json", {"items": resolved})
        print(json.dumps({"items": len(resolved), "generated": len(jobs), "judges_complete": 0}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("v1", "v2", "phrase-table", "prepared", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("code-commit", "model-revision", "physical-gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
