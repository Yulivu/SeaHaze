#!/usr/bin/env python3
"""Resume one behavior shard, then its assigned judge; yield to later work."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import os
import signal
import sys
import time
from pathlib import Path

from scripts.reset_reclaim_worker import private_create, register, spawn


def before(deadline):
    return dt.datetime.now(dt.timezone.utc) < deadline


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or os.getpid() != os.getpgrp():
        raise RuntimeError("deadline and isolated worker session required")
    root = args.root
    registry = root / "registered_processes.jsonl"
    state = root / f"behavior_worker_gpu{args.gpu}"
    state.mkdir(mode=0o700, exist_ok=True)
    family = ("qwen", "gemma")[int(args.gpu)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, RESET_ALLOW_LOCAL_MODEL="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    active = None
    run_id = str(time.time_ns())
    with (state / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(registry, os.getpid(), "scripts.reset_behavior_queue")

        def attempt(command, module, phase):
            nonlocal active
            for number in range(3):
                if not before(deadline):
                    return False
                log = state / f"{phase}_{run_id}_{number}.log"
                active = spawn(command, env, log, registry, module)
                result = active.wait()
                active = None
                if result == 0:
                    return True
                time.sleep(15)
            private_create(state / f"{phase}_failed_{run_id}.json", {"attempts": 3})
            return False

        def fallback(handoff, index):
            nonlocal active
            command = [sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu", args.gpu,
                       "--allow-shared-idle", "--until-handoff", "--handoff-file", str(handoff)]
            active = spawn(command, env, state / f"fallback_{run_id}_{index}.log", registry,
                           "scripts.reset_gpu_bounded_load")
            active.wait()
            active = None

        try:
            completed = state / "generation_complete.json"
            if not completed.exists():
                command = [sys.executable, "-m", "scripts.reset_behavior_v4", "infer", "--out", str(args.behavior),
                           "--model", str(args.model), "--gpu", args.gpu, "--execute"]
                if attempt(command, "scripts.reset_behavior_v4", "generation"):
                    private_create(completed, {"gpu": args.gpu, "complete": True})
                    private_create(root / f"publish_request_behavior_gpu{args.gpu}.json",
                                   {"paths": [str(args.behavior / f"gpu{args.gpu}"),
                                              str(args.behavior / "manifest_private.json"),
                                              str(args.behavior / "items_private.json")]})
            ready = args.judge / "ready.json"
            index = 0
            while before(deadline) and completed.exists() and not ready.exists():
                fallback(ready, index)
                index += 1
                if not ready.exists():
                    time.sleep(15)
            judged = state / "judge_complete.json"
            if before(deadline) and completed.exists() and ready.exists() and not judged.exists():
                command = [sys.executable, "-m", "scripts.reset_active_rejudge", "judge", "--out", str(args.judge),
                           "--model", str(args.judge_model), "--family", family, "--gpu", args.gpu,
                           "--batch", "32", "--gpu-memory-utilization", "0.35", "--execute"]
                if attempt(command, "scripts.reset_active_rejudge", "judge"):
                    private_create(judged, {"family": family, "complete": True})
                    private_create(root / f"publish_request_behavior_judge_{family}.json",
                                   {"paths": [str(args.judge / family), str(args.judge / "jobs_private.json"),
                                              str(args.judge / "manifest_private.json")]})
            while before(deadline):
                fallback(state / f"later_{run_id}_{index}.handoff", index)
                index += 1
                time.sleep(30)
        finally:
            if active is not None and active.poll() is None:
                os.killpg(active.pid, signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "behavior", "judge", "model", "judge-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--deadline", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
