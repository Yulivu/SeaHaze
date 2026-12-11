#!/usr/bin/env python3
"""Run P7 raw-history base-rate jobs with private resumable checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from pathlib import Path

from scripts.reset_p7_core_build import file_digest
from scripts.reset_p7_core_finalize import read_rows, verify_generated
from scripts.reset_p7_generate_updates import ensure_preload_capacity, validate_candidate_summary
from scripts.reset_p7_judge_run import validate_prejudge
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.core_p7_checks import raw_base_rate_jobs, summarize_raw_base_rates
from seahaze.reset.core_p7_ids import read_id_manifest, verify_f2_split
from seahaze.reset.core_p7_source import recover_sources
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def completed_base_rates(directory, jobs):
    found = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected P7 base-rate checkpoint filename")
        index = int(match.group(1))
        if index >= len(jobs):
            raise ValueError("P7 base-rate checkpoint index out of range")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if (row.get("item_id") != jobs[index]["item_id"] or row.get("status") != "ok"
                or not isinstance(row.get("response_text_private"), str)
                or not isinstance(row.get("output_tokens"), int) or not 0 <= row["output_tokens"] <= 64):
            raise ValueError("P7 base-rate checkpoint identity or response invalid")
        if index in found:
            raise ValueError("duplicate P7 base-rate checkpoint")
        found[index] = row
    return found


def base_rate_checkpoints(jobs, provider, directory, *, check_gpu, seed):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    found = completed_base_rates(directory, jobs)
    for index, job in enumerate(jobs):
        if index in found:
            continue
        check_gpu()
        results = provider.generate([job], max_new_tokens=64, seed=seed + index)
        if (len(results) != 1 or not isinstance(results[0].text, str)
                or not isinstance(results[0].output_tokens, int) or not 0 <= results[0].output_tokens <= 64):
            raise ValueError("P7 base-rate model returned invalid coverage or token count")
        row = {"item_id": job["item_id"], "status": "ok", "response_text_private": results[0].text,
               "input_tokens": results[0].input_tokens, "output_tokens": results[0].output_tokens}
        for attempt in range(10_000):
            try:
                _private_create(directory / f"{index:06d}.{attempt:04d}.json", row)
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("P7 base-rate checkpoint attempts exhausted")
        found[index] = row
        if len(found) % 50 == 0 or len(found) == len(jobs):
            print(json.dumps({"phase": "p7_raw_base_rate", "complete": len(found), "total": len(jobs)}), flush=True)
    verified = completed_base_rates(directory, jobs)
    if len(verified) != len(jobs):
        raise ValueError("P7 base-rate checkpoint coverage incomplete")
    return [verified[index] for index in range(len(jobs))]


def run(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P7 local execution requires explicit authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("P7 base-rate visible GPU mismatch")
    if (args.model.name != args.model_revision or "qwen" not in args.model_revision.lower()
            or not 0 < args.gpu_memory_utilization <= 0.8 or args.max_model_len <= 64):
        raise ValueError("invalid P7 base-rate model or resource configuration")
    paths = [args.sealed_ids, args.reserved_ids, args.dev_ids]
    if len({(path.stat().st_dev, path.stat().st_ino) for path in paths}) != 3:
        raise ValueError("independent identifier manifests must be distinct files")
    sealed, reserved_list, dev_list = [read_id_manifest(path) for path in paths]
    active, reserved = verify_f2_split(sealed, reserved_list, dev_list, seed=args.f2_seed)
    items = read_rows(args.items)
    validate_candidate_summary(args.items, args.candidate_summary, len(items))
    resolved, _, _ = verify_generated(args.items, items, args.update_dir)
    core = validate_prejudge(args.core_dir, resolved)

    def source_rows():
        with args.f2_candidates.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    sources = recover_sources(source_rows(), dev_base_ids=set(dev_list), reserved_base_ids=reserved)
    if {source["base_id"] for source in sources} != active:
        raise ValueError("raw history source coverage does not match independent F2 IDs")
    jobs, missing = raw_base_rate_jobs(core, sources, per_cell=30, seed=args.seed)
    manifest = {"run_id": args.run_id, "code_commit": args.code_commit, "model_revision": args.model_revision,
                "seed": args.seed, "f2_seed": args.f2_seed, "jobs": len(jobs), "per_cell": 30,
                "thinking": False, "temperature": 0, "max_new_tokens": 64, "backend": "vllm", "batch_items": 1,
                "physical_gpu": args.physical_gpu, "max_model_len": args.max_model_len,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "input_digests_private": [file_digest(path) for path in
                                          [args.items, args.candidate_summary, args.update_dir / "summary_private.json",
                                           args.core_dir / "summary_private.json", args.f2_candidates, *paths]]}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 base-rate worker already running") from None
        manifest_path = args.out / "manifest_private.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("P7 base-rate manifest mismatch")
        else:
            _private_create(manifest_path, manifest)
        if (args.out / "summary_private.json").exists():
            raise ValueError("P7 base-rate run already completed; do not overwrite")
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        responses = base_rate_checkpoints(jobs, provider, args.out / "rows_private",
                                          check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu), seed=args.seed)
        _, report = summarize_raw_base_rates(jobs, responses, minimum_per_cell=30, maximum_rate=0.10)
        _private_create(args.out / "summary_private.json", {"stage": "p7_raw_base_rate", "complete": True,
                                                           "jobs": len(jobs), "sampling_shortfalls": missing,
                                                           **report})
        print(json.dumps({"phase": "p7_raw_base_rate_complete", "jobs": len(jobs),
                          "cells_short": len(missing), "sample_complete": report["sample_complete"]}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "candidate-summary", "update-dir", "core-dir", "f2-candidates", "sealed-ids",
                 "reserved-ids", "dev-ids", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("model-revision", "code-commit", "run-id"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--f2-seed", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
