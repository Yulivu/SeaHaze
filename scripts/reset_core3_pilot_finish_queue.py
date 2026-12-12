#!/usr/bin/env python3
"""Wait for both pilot judges, then run the CPU-only construction audit once."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import sys
import time
from pathlib import Path

from scripts.reset_core3_pilot_coordinator import infrastructure, infrastructure_alive
from scripts.reset_core3_pilot_run import before
from scripts.reset_reclaim_worker import register, spawn


def ready(runtime):
    try:
        return all(json.loads((runtime / f"{family}_complete.json").read_bytes()).get("complete") is True
                   for family in ("qwen", "gemma"))
    except (OSError, ValueError, TypeError):
        return False


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    manifest = json.loads((args.runtime / "manifest_private.json").read_bytes())
    if (deadline.tzinfo is None or not before(deadline) or deadline != dt.datetime.fromisoformat(manifest["deadline"])
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)):
        raise RuntimeError("future frozen deadline and isolated session required")
    registry = args.root / "registered_processes.jsonl"
    infra = infrastructure(args.root, deadline)
    with (args.root / "pilot_finish_queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(registry, os.getpid(), "scripts.reset_core3_pilot_finish_queue")
        while before(deadline) and not ready(args.runtime):
            if not infrastructure_alive(infra):
                raise RuntimeError("independent infrastructure stopped")
            time.sleep(10)
        if not before(deadline) or not infrastructure_alive(infra):
            return
        cmd = [sys.executable, "-m", "scripts.reset_core3_pilot_finish", "--runtime", str(args.runtime),
               "--source", str(args.source), "--ids", str(args.ids), "--ack-path", str(args.ack_path),
               "--out", str(args.out), "--commit", args.commit, "--reclaim", str(args.root)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        spawn(cmd, env, args.root / "pilot_finish.log", registry, "scripts.reset_core3_pilot_finish")


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "runtime", "source", "ids", "ack-path", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
