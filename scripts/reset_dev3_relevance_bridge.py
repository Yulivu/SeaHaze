#!/usr/bin/env python3
"""Reuse completed early Gemma votes when the main dev3 queue prepares shard 1."""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import shutil
import time
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_p13_relevance_run import completed, load_jobs


def same_preparation(early, target):
    left, left_jobs = load_jobs(early)
    right, right_jobs = load_jobs(target)
    return left == right and left_jobs == right_jobs


def install_noreplace(source, target):
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) == 0:
        return True
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        return False
    raise OSError(err, os.strerror(err))


def run(root, staging, result, seconds, code_commit, model_revision):
    early = root / "early_relevance_part1_20261212"
    manifest, jobs = load_jobs(early)
    family = early / "gemma"
    config = json.loads((family / "manifest_private.json").read_bytes())
    expected = {"stage": "p13_relevance_judge", "family": "gemma", "model_revision": model_revision,
                "jobs_digest_private": manifest["jobs_digest_private"], "code_commit": code_commit,
                "backend": "vllm", "thinking": False, "temperature": 0, "max_new_tokens": 64,
                "template_input": "native_token_ids", "physical_gpu": "1", "gpu_memory_utilization": 0.35,
                "max_model_len": 4096, "batch_items": 4}
    if (manifest.get("code_commit") != code_commit or config != expected
            or len(completed(family / "rows_private", jobs, "gemma")) != len(jobs)):
        raise ValueError("early Gemma checkpoints are incomplete or incompatible")
    staging.mkdir(mode=0o700)
    staged = staging / "gemma"
    shutil.copytree(family, staged)
    target = root / "relevance_part1"
    deadline = time.monotonic() + seconds
    outcome = "deadline"
    while time.monotonic() < deadline:
        state = json.loads((root / "result_status.json").read_bytes())
        stage = state.get("stage")
        if stage not in {"given_eight", "dual_relevance"}:
            outcome = "queue_left_expected_stages"
            break
        if (target / "manifest_private.json").is_file():
            if not same_preparation(early, target):
                raise ValueError("main relevance preparation differs from early preparation")
            outcome = "installed" if install_noreplace(staged, target / "gemma") else "main_worker_started_first"
            break
        time.sleep(0.1 if stage == "dual_relevance" else 5)
    private_write(result, {"outcome": outcome, "family": "gemma", "jobs": len(jobs),
                           "source": str(early), "target": str(target)})


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "staging", "result"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--seconds", type=int, default=36000)
    args = parser.parse_args()
    run(args.root, args.staging, args.result, args.seconds, args.code_commit, args.model_revision)


if __name__ == "__main__":
    main()
