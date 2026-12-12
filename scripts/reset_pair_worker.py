#!/usr/bin/env python3
"""Deadline-bound pair-scoring worker with checkpoint resume and idle fallback."""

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


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or os.getpid() != os.getpgrp():
        raise RuntimeError("deadline and worker session must be explicit")
    if not args.out.is_dir() or not args.model.is_dir():
        raise ValueError("missing candidate pool or model")
    registry = args.root / "registered_processes.jsonl"
    state = args.root / f"pair_worker_gpu{args.gpu}"
    state.mkdir(mode=0o700, exist_ok=True)
    with (state / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(registry, os.getpid(), "scripts.reset_pair_worker")
        run_id = str(time.time_ns())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, RESET_ALLOW_LOCAL_MODEL="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONUNBUFFERED="1")
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        active = None
        try:
            batch = args.batch
            attempts = range(0) if (state / "pair_failed.json").exists() else range(3)
            for attempt in attempts:
                if dt.datetime.now(dt.timezone.utc) >= deadline:
                    return
                log = state / f"pair_{run_id}_{attempt}.log"
                command = [sys.executable, "-m", "scripts.reset_pair_pool", "infer", "--out", str(args.out),
                           "--model", str(args.model), "--gpu", args.gpu, "--batch", str(batch),
                           "--gpu-memory-utilization", "0.35", "--execute"]
                active = spawn(command, env, log, registry, "scripts.reset_pair_pool")
                code = active.wait()
                active = None
                if code == 0:
                    if not (state / "pair_complete.json").exists():
                        private_create(state / "pair_complete.json", {"gpu": args.gpu, "complete": True})
                    break
                text = log.read_text(encoding="utf8", errors="replace").lower()
                if "out of memory" in text or "cuda oom" in text:
                    batch = max(1, batch // 2)
                time.sleep(15)
            else:
                if not (state / "pair_failed.json").exists():
                    private_create(state / "pair_failed.json", {"gpu": args.gpu, "attempts": 3})
            for attempt in range(10000):
                if dt.datetime.now(dt.timezone.utc) >= deadline:
                    return
                handoff = state / f"fallback_{run_id}_{attempt}.handoff"
                command = [sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu", args.gpu,
                           "--allow-shared-idle", "--until-handoff", "--handoff-file", str(handoff)]
                active = spawn(command, env, state / f"fallback_{run_id}_{attempt}.log", registry,
                               "scripts.reset_gpu_bounded_load")
                active.wait()
                active = None
                time.sleep(30)
        finally:
            if active is not None and active.poll() is None:
                os.killpg(active.pid, signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--batch", type=int, default=64)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
