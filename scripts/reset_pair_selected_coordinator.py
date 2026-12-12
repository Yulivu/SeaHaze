#!/usr/bin/env python3
"""Queue selected-pair work after the ongoing behavior report is complete."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

from scripts.reset_behavior_coordinator import prepare, report
from scripts.reset_pair_selected_generate import CONDITIONS
from scripts.reset_reclaim_watch import eligible_process
from scripts.reset_reclaim_worker import private_create, register, spawn


def ready(root):
    return (all((root / f"behavior_worker_gpu{gpu}" / name).is_file()
                for gpu in (0, 1) for name in ("generation_complete.json", "judge_complete.json"))
            and (root / "behavior_result/RESULT_BEHAVIOR.md").is_file()
            and (root / "publish_request_behavior_report.json").is_file())


def active_entries(registry):
    entries = []
    for line in registry.read_text().splitlines():
        try:
            entry = json.loads(line)
            if eligible_process(entry):
                cmd = (Path("/proc") / str(entry["pid"]) / "cmdline").read_bytes().split(b"\0")
                entries.append((entry, [os.fsdecode(value) for value in cmd if value]))
        except (OSError, ValueError, KeyError):
            continue
    return entries


def option(command, name):
    try:
        return command[command.index(name) + 1]
    except (ValueError, IndexError):
        return None


def retiring(entries, root):
    """Find only completed behavior queues and their own synthetic fallback."""
    workers, loads = [], []
    for entry, command in entries:
        module = entry["module"]
        if module == "scripts.reset_behavior_queue" and option(command, "--root") == str(root):
            gpu = option(command, "--gpu")
            if gpu not in ("0", "1"):
                raise ValueError("behavior worker has no known GPU")
            workers.append(entry)
        elif module == "scripts.reset_gpu_bounded_load":
            handoff = option(command, "--handoff-file")
            if handoff and Path(handoff).parent in {root / "behavior_worker_gpu0", root / "behavior_worker_gpu1"}:
                loads.append(entry)
        elif module in {"scripts.reset_behavior_v4", "scripts.reset_active_rejudge"}:
            if option(command, "--out") in {str(root / "behavior_v4"), str(root / "behavior_judge")}:
                raise RuntimeError("behavior formal work is still active")
    if len(workers) > 2:
        raise RuntimeError("unexpected number of behavior queues")
    return workers, loads


def release_previous(root, registry, deadline):
    if not ready(root):
        raise RuntimeError("behavior report dependency is incomplete")
    workers, _ = retiring(active_entries(registry), root)
    for entry in workers:
        if eligible_process(entry):
            os.killpg(entry["pid"], signal.SIGTERM)
    end = min(time.monotonic() + 90, time.monotonic() + max(0, (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()))
    while time.monotonic() < end:
        workers, loads = retiring(active_entries(registry), root)
        if not workers and not loads:
            return
        time.sleep(1)
    raise RuntimeError("previous behavior queues or their synthetic load did not exit")


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or os.getpid() != os.getpgrp():
        raise RuntimeError("timezone-aware deadline and isolated session required")
    root, registry = args.root, args.root / "registered_processes.jsonl"
    with (root / "selected_coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(registry, os.getpid(), "scripts.reset_pair_selected_coordinator")
        while dt.datetime.now(dt.timezone.utc) < deadline and not ready(root):
            time.sleep(10)
        if dt.datetime.now(dt.timezone.utc) >= deadline:
            return
        release_previous(root, registry, deadline)
        if dt.datetime.now(dt.timezone.utc) >= deadline:
            return
        for gpu, judge_model in (("0", args.qwen), ("1", args.gemma)):
            cmd = [sys.executable, "-m", "scripts.reset_pair_selected_worker", "--root", str(root),
                   "--out", str(args.out), "--judge", str(args.judge), "--model", str(args.qwen),
                   "--judge-model", str(judge_model), "--gpu", gpu, "--deadline", args.deadline]
            spawn(cmd, dict(os.environ, PYTHONUNBUFFERED="1"), root / f"selected_launcher_gpu{gpu}.log",
                  registry, "scripts.reset_pair_selected_worker")
        while dt.datetime.now(dt.timezone.utc) < deadline:
            generated = all((root / f"selected_worker_gpu{gpu}/generation_complete.json").is_file() for gpu in (0, 1))
            if generated and not (args.judge / "ready.json").exists():
                prepare(args.out, args.judge, args.qwen, conditions=CONDITIONS, expected_items=293)
            judged = all((root / f"selected_worker_gpu{gpu}/judge_complete.json").is_file() for gpu in (0, 1))
            if generated and judged:
                output = root / "selected_result"
                report(args.out, args.judge, args.qwen, output, conditions=CONDITIONS, selected=True)
                private_create(root / "publish_request_selected_report.json", {"paths": [str(output)]})
                return
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "judge", "qwen", "gemma"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
