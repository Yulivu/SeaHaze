#!/usr/bin/env python3
"""Repeat all 100 existing P12 self-check prompts with the local Llama judge."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_p12_unique import completed, digest, load_run
from seahaze.reset.p12_conditional import truth
from seahaze.reset.p12_unique import native_generate, native_prompt_ids, parse_answer


def sample_jobs(source, conditional, model_revision):
    info = json.loads((conditional / "manifest_private.json").read_text(encoding="utf-8"))
    if (info.get("stage") != "p12_conditional" or Path(info.get("source", "")) != source
            or info.get("source_manifest_digest_private") != digest(source / "manifest_private.json")):
        raise ValueError("P12 self-check source provenance mismatch")
    manifest, jobs = load_run(source)
    old = json.loads((conditional / "llama" / "manifest_private.json").read_text(encoding="utf-8"))
    if (old.get("family") != "llama" or old.get("model_revision") != model_revision
            or old.get("jobs_digest_private") != manifest["jobs_digest_private"]
            or old.get("thinking") is not False or old.get("temperature") != 0
            or old.get("backend") != "vllm" or old.get("max_new_tokens") != 64
            or old.get("template_input") != "native_token_ids"):
        raise ValueError("P12 self-check model provenance mismatch")
    ids = set(manifest["selfcheck_ids_private"])
    sample = [job for job in jobs if job["item_id"] in ids]
    if len(ids) != 100 or len(sample) != 100 or {job["item_id"] for job in sample} != ids:
        raise ValueError("P12 self-check sample incomplete")
    indices = {job["item_id"]: index for index, job in enumerate(sample)}
    previous = completed(conditional / "llama" / "rows_private", jobs, "llama")
    previous = {indices[jobs[index]["item_id"]]: row for index, row in previous.items()
                if jobs[index]["item_id"] in indices}
    return manifest, sample, previous


def counts(sample, rows):
    result = {"judged": len(rows), "correct": 0, "zero": 0, "wrong_number": 0, "invalid": 0}
    for i, row in rows.items():
        vote = row["vote"]
        if vote is None:
            result["invalid"] += 1
        elif vote == truth(sample[i]):
            result["correct"] += 1
        elif vote == 0:
            result["zero"] += 1
        else:
            result["wrong_number"] += 1
    return result


def run(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P12 local self-check not authorized")
    if (args.physical_gpu not in {"0", "1"} or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu
            or "llama" not in str(args.model).lower() or args.model.name != args.model_revision
            or not 0 < args.gpu_memory_utilization <= 0.8 or args.batch_items < 1):
        raise ValueError("invalid P12 self-check resource or model")
    manifest, jobs, previous = sample_jobs(args.source, args.conditional, args.model_revision)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows_private"
    rows_dir.mkdir(exist_ok=True, mode=0o700)
    config = {"stage": "p12_llama_full_selfcheck", "code_commit": args.code_commit,
              "source_manifest_digest_private": digest(args.source / "manifest_private.json"),
              "source_jobs_digest_private": manifest["jobs_digest_private"], "jobs": len(jobs),
              "model_revision": args.model_revision, "thinking": False, "temperature": 0,
              "backend": "vllm", "max_new_tokens": 64, "template_input": "native_token_ids",
              "physical_gpu": args.physical_gpu, "gpu_memory_utilization": args.gpu_memory_utilization,
              "max_model_len": args.max_model_len, "batch_items": args.batch_items}
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P12 self-check already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError("P12 self-check configuration differs")
        else:
            _private_create(path, config)
        found = completed(rows_dir, jobs, "llama")
        if set(previous) & set(found):
            raise ValueError("P12 duplicate previous self-check judgment")
        found = previous | found
        pending = [i for i in range(len(jobs)) if i not in found]
        if pending:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
            if any(len(native_prompt_ids(tokenizer, job["messages"])) + 64 > args.max_model_len for job in jobs):
                raise ValueError("P12 self-check context overflow")
            del tokenizer
            ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
            from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

            provider = VLLMTextProvider(LocalRuntimeConfig(
                model_path=str(args.model), max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch_items,
                chat_template_kwargs={"enable_thinking": False},
            ))
            ensure_gpu_headroom(args.physical_gpu)
            for start in range(0, len(pending), args.batch_items):
                ensure_gpu_headroom(args.physical_gpu)
                indices = pending[start:start + args.batch_items]
                outputs = native_generate(provider, [jobs[index] for index in indices])
                if len(outputs) != len(indices):
                    raise ValueError("P12 self-check generation incomplete")
                ensure_gpu_headroom(args.physical_gpu)
                for index, output in zip(indices, outputs, strict=True):
                    if (not isinstance(output.get("text"), str) or type(output.get("output_tokens")) is not int
                            or not 0 <= output["output_tokens"] <= 64):
                        raise ValueError("invalid P12 self-check response")
                    row = {"item_id": jobs[index]["item_id"], "family": "llama",
                           "response_private": output["text"], "output_tokens": output["output_tokens"],
                           "vote": parse_answer(output["text"], jobs[index]["r_count"])}
                    for attempt in range(10_000):
                        try:
                            _private_create(rows_dir / f"{index:06d}.{attempt:04d}.json", row)
                            break
                        except FileExistsError:
                            continue
                    else:
                        raise RuntimeError("P12 self-check checkpoint attempts exhausted")
        found = completed(rows_dir, jobs, "llama")
        if set(previous) & set(found):
            raise ValueError("P12 duplicate previous self-check judgment")
        found = previous | found
        if len(found) != 100:
            raise ValueError("P12 self-check judgments incomplete")
        print(json.dumps(counts(jobs, found)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "conditional", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("model-revision", "code-commit", "physical-gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--batch-items", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    main()
