#!/usr/bin/env python3
"""Bounded synthetic fallback; real dev3 work and other GPU users take priority."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts.reset_dev3_behavior_queue import launch, save_status


def gpu_utilization():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()
    return {int(index): int(util) for index, util in (row.split(",") for row in rows)}


def fallback_allowed(root, state, gpu):
    stage = state.get("stage")
    if stage == "event_retry" and gpu == 1:
        requests, votes = root / "retry" / "requests", root / "retry" / "votes"
        return (requests.is_dir() and votes.is_dir()
                and not any(not (votes / path.name).exists() for path in requests.glob("*.json")))
    # The shared-idle guard yields as soon as any pre-existing process uses
    # compute, or a new GPU process appears. Stage changes also stop the load.
    return stage in {"event_retry", "none_latest", "given_eight", "dual_relevance", "hf_detector",
                     "failed", "complete"}


def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)


def run(args):
    os.umask(0o077)
    start, zero_since = time.monotonic(), {0: None, 1: None}
    workers = {0: None, 1: None}
    starts = {0: 0, 1: 0}
    last_launch = {0: float("-inf"), 1: float("-inf")}
    status = args.root / "idle_watchdog_status.json"
    previous_stage = None

    def terminate(_signum, _frame):
        raise SystemExit(0)

    previous_handlers = {signum: signal.signal(signum, terminate) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        while time.monotonic() - start < args.seconds:
            now = time.monotonic()
            try:
                state = json.loads((args.root / "result_status.json").read_bytes())
                utilization = gpu_utilization()
                if set(utilization) != {0, 1}:
                    raise ValueError("GPU inventory mismatch")
                allowed = {gpu: fallback_allowed(args.root, state, gpu) for gpu in (0, 1)}
            except (OSError, ValueError, subprocess.SubprocessError):
                state, utilization, allowed = {}, {}, {0: False, 1: False}
            stage = state.get("stage")
            for gpu in (0, 1):
                process = workers[gpu]
                if stage != previous_stage:
                    zero_since[gpu] = None
                if process is not None and process.poll() is not None:
                    workers[gpu] = process = None
                    zero_since[gpu] = None
                if process is not None and (not allowed[gpu] or stage != previous_stage):
                    stop(process)
                    workers[gpu] = process = None
                    zero_since[gpu] = None
                if process is not None:
                    continue
                if not allowed[gpu] or utilization.get(gpu) != 0:
                    zero_since[gpu] = None
                    continue
                if zero_since[gpu] is None:
                    zero_since[gpu] = now
                if now - zero_since[gpu] >= 180 and now - last_launch[gpu] >= 60:
                    command = [sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu", str(gpu),
                               "--allow-shared-idle", "--seconds", "600"]
                    workers[gpu] = launch(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                          log=args.root / f"idle_fallback_gpu{gpu}.log")
                    last_launch[gpu] = now
                    starts[gpu] += 1
            save_status(status, {"stage": "watching", "synthetic_only": True,
                                 "elapsed_seconds": int(now - start), "gpu_utilization": utilization,
                                 "fallback_allowed": allowed, "launches": starts,
                                 "fallback_pids": {gpu: p.pid if p and p.poll() is None else None
                                                   for gpu, p in workers.items()}})
            previous_stage = stage
            time.sleep(2)
    finally:
        for process in workers.values():
            stop(process)
        save_status(status, {"stage": "stopped", "synthetic_only": True, "launches": starts})
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=36000)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 36000:
        parser.error("watchdog duration must be at most 10 hours")
    run(args)


if __name__ == "__main__":
    main()
