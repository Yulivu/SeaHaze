#!/usr/bin/env python3
"""Publish a pair report only after both complete scientific shards exist."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.reset_active_rejudge import private_create
from scripts.reset_reclaim_worker import register


def stage(root):
    states = [root / f"pair_worker_gpu{gpu}" for gpu in (0, 1)]
    if any((s / "pair_failed.json").exists() for s in states):
        return "failed"
    if all((s / "pair_complete.json").exists() for s in states):
        return "complete"
    return "waiting"


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or os.getpid() != os.getpgrp():
        raise RuntimeError("deadline and coordinator session must be explicit")
    root = args.root
    with (root / "pair_coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(root / "registered_processes.jsonl", os.getpid(), "scripts.reset_pair_coordinator")
        while dt.datetime.now(dt.timezone.utc) < deadline:
            status = stage(root)
            if status == "failed":
                return
            if status == "complete":
                output = root / "result_2"
                if output.exists():
                    raise RuntimeError("pair report output already exists")
                subprocess.run([sys.executable, "-m", "scripts.reset_pair_report", "--pool", str(root / "pair_pool"),
                                "--out", str(output)], check=True)
                private_create(root / "publish_request_pair_report.json", {"paths": [str(output),
                               str(root / "pair_pool")]})
                return
            time.sleep(min(10, max(0, (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
