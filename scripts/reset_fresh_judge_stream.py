#!/usr/bin/env python3
"""Judge completed fresh update batches on a second GPU while generation runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from scripts.reset_fresh_generate_stage import MemoryGuard, private_write
from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_assembly import _CHANGED
from seahaze.reset.fresh_judges import build_fresh_judge_jobs, generate_fresh_judge_votes
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


def read_ready_batch(directory, index):
    intent_path = directory / f"batch_{index:03d}_intent_private.json"
    result_path = directory / f"batch_{index:03d}_results_private.json"
    if not result_path.exists():
        return None
    try:
        intent_bytes, result_bytes = intent_path.read_bytes(), result_path.read_bytes()
        if not intent_bytes.endswith(b"\n") or not result_bytes.endswith(b"\n"):
            return None
        candidates = json.loads(intent_bytes)["candidates"]
        results = json.loads(result_bytes)["event_results"]
    except json.JSONDecodeError:
        return None  # producer has not completed its exclusive write
    jobs, rejected = [], 0
    for row in candidates:
        events = []
        for raw in row["events"]:
            raw = {**raw, "reset_type": ResetType(raw["reset_type"]),
                   "operation": Operation(raw["operation"]), "ambiguity": Ambiguity(raw["ambiguity"])}
            events.append(EventPlan(**raw))
        required = {event.setting_id for event in events if event.operation in _CHANGED}
        if not required <= results.keys():
            raise ValueError("fresh generation batch coverage incomplete")
        resolved = {key: results[key] for key in required}
        if any(value.get("success") is not True for value in resolved.values()):
            rejected += 1
            continue
        jobs.extend(build_fresh_judge_jobs(events, resolved))
    required_all = {event["setting_id"] for row in candidates for event in row["events"]
                    if event["operation"] in {"revise", "revoke", "mention"}}
    if set(results) != required_all or len({job["item_id"] for job in jobs}) != len(jobs):
        raise ValueError("fresh generation batch event identities invalid")
    return jobs, rejected, hashlib.sha256(intent_bytes).hexdigest(), hashlib.sha256(result_bytes).hexdigest()


def judge_batch(directory, out, index, provider, family):
    batch = read_ready_batch(directory, index)
    if batch is None:
        return None
    jobs, rejected, intent_hash, results_hash = batch
    private_write(out / f"batch_{index:03d}_intent_private.json", {"intent_digest_private": intent_hash,
                  "results_digest_private": results_hash, "family": family, "jobs": len(jobs)})
    votes = generate_fresh_judge_votes(provider, jobs, family=family, seed=20261220 + index)
    private_write(out / f"batch_{index:03d}_votes_private.json", {**votes,
                  "intent_digest_private": intent_hash, "results_digest_private": results_hash})
    return {"judge_jobs": len(jobs), "generation_rejected": rejected}


def producer_alive(pid, expected_script):
    p = Path("/proc") / str(pid)
    try:
        return ((p / "stat").read_text().split()[2] != "Z"
                and str(expected_script).encode() in (p / "cmdline").read_bytes().split(b"\0"))
    except (OSError, IndexError):
        return False


def main():
    parser = argparse.ArgumentParser()
    for name in ("generation-root", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--family", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--memory-utilization", type=float, default=0.35)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (not args.execute or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)
            or args.family not in str(args.model).lower() or not args.model.is_dir()
            or len(args.code_commit) != 40 or not 0 < args.memory_utilization <= 0.5):
        raise RuntimeError("fresh judge execution configuration invalid")
    launch = json.loads((args.generation_root / "launch_private.json").read_bytes())
    source = args.generation_root / "run"
    manifest = json.loads((source / "manifest_private.json").read_bytes())
    if (launch.get("stage") != "fresh_update_generation_only"
            or manifest.get("stage") != "fresh_update_generation_only"
            or launch.get("code_commit") != manifest.get("code_commit") or args.out.exists()
            or (source / f"{args.family}_judge_claim_private.json").exists()):
        raise RuntimeError("fresh judge generation provenance or output invalid")
    guard = MemoryGuard(args.gpu)
    free, total = guard.memory()
    if total <= 0 or free - total * args.memory_utilization < total * 0.20:
        raise RuntimeError("fresh judge GPU allocation exceeds available headroom")
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    private_write(args.out / "manifest_private.json", {"stage": "fresh_dual_judge_part",
                  "family": args.family, "code_commit": args.code_commit, "model": str(args.model),
                  "generation_commit": launch["code_commit"], "gpu": args.gpu})
    guard.thread.start()
    provider = VLLMTextProvider(LocalRuntimeConfig(model_path=str(args.model), max_model_len=4096,
                              gpu_memory_utilization=args.memory_utilization, max_num_seqs=32,
                              chat_template_kwargs={"enable_thinking": False}))
    private_write(source / f"{args.family}_judge_claim_private.json", {"output_private": str(args.out)})
    expected = (int(manifest["candidates"]) + int(manifest["batch_size"]) - 1) // int(manifest["batch_size"])
    done, total_jobs, rejected = set(), 0, 0
    producer_script = args.generation_root / "scripts/reset_fresh_generate_stage.py"
    while True:
        for index in range(expected):
            if index in done:
                continue
            result = judge_batch(source, args.out, index, provider, args.family)
            if result is not None:
                done.add(index)
                total_jobs += result["judge_jobs"]
                rejected += result["generation_rejected"]
                print(json.dumps({"phase": "fresh_judge", "family": args.family,
                                  "batches_complete": len(done), "jobs": total_jobs}), flush=True)
        if ((len(done) == expected and (source / "summary_private.json").exists())
                or not producer_alive(launch["pid"], producer_script)):
            break
        time.sleep(2)
    complete = len(done) == expected and (source / "summary_private.json").exists()
    private_write(args.out / "summary_private.json", {"stage": "fresh_judge_part", "family": args.family,
                  "complete": complete, "batches": len(done), "jobs": total_jobs,
                  "generation_rejected": rejected})
    print(json.dumps({"phase": "fresh_judge_stopped", "family": args.family, "complete": complete,
                      "batches": len(done), "jobs": total_jobs}), flush=True)
    guard.stop.set()


if __name__ == "__main__":
    main()
