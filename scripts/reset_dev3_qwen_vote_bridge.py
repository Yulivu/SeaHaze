#!/usr/bin/env python3
"""Install complete early Qwen votes with explicit GPU migration provenance."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from scripts.reset_dev3_relevance_bridge import install_noreplace, same_preparation
from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_p13_relevance_run import completed, load_jobs


def destination_config(source):
    if source.get("family") != "qwen" or source.get("physical_gpu") != "1":
        raise ValueError("unexpected early Qwen allocation")
    return {**source, "physical_gpu": "0"}


def run(root, staging, result, seconds, code_commit, model_revision):
    early = root / "early_relevance_part1_20261212"
    prep, jobs = load_jobs(early)
    family = early / "qwen"
    config = json.loads((family / "manifest_private.json").read_bytes())
    expected = {"stage": "p13_relevance_judge", "family": "qwen", "model_revision": model_revision,
                "jobs_digest_private": prep["jobs_digest_private"], "code_commit": code_commit,
                "backend": "vllm", "thinking": False, "temperature": 0, "max_new_tokens": 64,
                "template_input": "native_token_ids", "physical_gpu": "1", "gpu_memory_utilization": 0.35,
                "max_model_len": 4096, "batch_items": 4}
    if (prep.get("code_commit") != code_commit or config != expected
            or len(completed(family / "rows_private", jobs, "qwen")) != len(jobs)):
        raise ValueError("early Qwen checkpoints are incomplete or incompatible")
    staging.mkdir(mode=0o700)
    staged = staging / "qwen"
    staged.mkdir(mode=0o700)
    shutil.copytree(family / "rows_private", staged / "rows_private")
    private_write(staged / "manifest_private.json", destination_config(config))
    private_write(staged / "reuse_provenance_private.json", {
        "source": str(family), "source_config": config, "actual_gpu_for_all_votes": "1",
        "destination_gpu_field_is_queue_assignment_only": True, "jobs": len(jobs),
        "note": "All votes were produced before this destination queue allocation; no votes produced on GPU0.",
    })
    target = root / "relevance_part1"
    deadline = time.monotonic() + seconds
    outcome = "deadline"
    while time.monotonic() < deadline:
        stage = json.loads((root / "result_status.json").read_bytes()).get("stage")
        if stage not in {"given_eight", "dual_relevance"}:
            outcome = "queue_left_expected_stages"
            break
        if (target / "manifest_private.json").is_file():
            if not same_preparation(early, target):
                raise ValueError("main relevance preparation differs from early preparation")
            outcome = "installed" if install_noreplace(staged, target / "qwen") else "main_worker_started_first"
            break
        time.sleep(0.1 if stage == "dual_relevance" else 5)
    private_write(result, {"outcome": outcome, "family": "qwen", "jobs": len(jobs),
                           "source": str(early), "target": str(target), "actual_vote_gpu": "1"})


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
