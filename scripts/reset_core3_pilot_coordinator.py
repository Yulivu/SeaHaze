#!/usr/bin/env python3
"""Queue only the pilot after selected-pair work and its publish finish."""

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

from scripts.reset_core3_pilot_run import before, ready_for_pilot, verified_records
from scripts.reset_pair_selected_coordinator import active_entries, option
from scripts.reset_reclaim_watch import eligible_process, process_start
from scripts.reset_reclaim_worker import register, spawn


def infrastructure(root, deadline):
    """Snapshot identity of the independent cutoff, sampler, and publisher."""
    guard = json.loads((root / "deadline_guard.json").read_bytes())
    sample = json.loads((root / "sampler_guard.json").read_bytes())
    publisher = json.loads((root / "resume_publisher_started.json").read_bytes())
    if (dt.datetime.fromisoformat(guard["deadline"]) != deadline
            or dt.datetime.fromisoformat(publisher["deadline"]) != deadline):
        raise RuntimeError("independent deadline differs from pilot")
    result = []
    for role, data in (("guard", guard), ("sampler", sample), ("publisher", publisher)):
        pid = data["pid"]
        command = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        decoded = [os.fsdecode(part) for part in command if part]
        if (type(pid) is not int or pid <= 1 or process_start(pid) is None
                or (role != "publisher" and not any("reclaim_guard_" in part for part in decoded))
                or (role == "publisher" and ("scripts.reset_reclaim_resume" not in decoded
                    or option(decoded, "--root") != str(root)
                    or option(decoded, "--deadline") != deadline.isoformat()))):
            raise RuntimeError("independent infrastructure identity invalid")
        result.append((pid, process_start(pid), tuple(decoded)))
    if len({row[0] for row in result}) != 3:
        raise RuntimeError("independent infrastructure processes overlap")
    return result


def infrastructure_alive(snapshot):
    try:
        return all(process_start(pid) == start and tuple(os.fsdecode(x) for x in
                   (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0") if x) == cmd
                   for pid, start, cmd in snapshot)
    except OSError:
        return False


def selected_entries(entries, root):
    """Identify only selected workers and their own yieldable synthetic loads."""
    workers, loads = {}, {}
    state_dirs = {root / f"selected_worker_gpu{gpu}" for gpu in (0, 1)}
    for entry, command in entries:
        module = entry["module"]
        if (module == "scripts.reset_pair_selected_worker" and option(command, "--root") == str(root)
                and option(command, "--out") == str(root / "pair_selected")
                and option(command, "--gpu") in ("0", "1")):
            workers[(entry["pid"], entry["start"])] = entry
        elif module == "scripts.reset_gpu_bounded_load":
            handoff = option(command, "--handoff-file")
            if handoff and Path(handoff).parent in state_dirs:
                loads[(entry["pid"], entry["start"])] = entry
        elif ((module == "scripts.reset_pair_selected_generate"
               and option(command, "--out") == str(root / "pair_selected"))
              or (module == "scripts.reset_active_rejudge"
                  and option(command, "--out") == str(root / "selected_judge"))):
            raise RuntimeError("selected formal work is still active")
    if len(workers) > 2 or len(loads) > 2:
        raise RuntimeError("unexpected selected process count")
    return list(workers.values()), list(loads.values())


def release_selected(root, deadline, infra):
    if not ready_for_pilot(root) or not infrastructure_alive(infra):
        raise RuntimeError("selected report or independent guard incomplete")
    registry = root / "registered_processes.jsonl"
    workers, _ = selected_entries(active_entries(registry), root)
    for entry in workers:
        if eligible_process(entry):
            os.killpg(entry["pid"], signal.SIGTERM)
    end = time.monotonic() + min(90, max(0, (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()))
    while time.monotonic() < end:
        workers, loads = selected_entries(active_entries(registry), root)
        if not workers and not loads:
            return
        if not infrastructure_alive(infra):
            raise RuntimeError("independent infrastructure stopped")
        time.sleep(1)
    raise RuntimeError("selected workers or synthetic loads did not yield")


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or not before(deadline) or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
        raise RuntimeError("future deadline and isolated session required")
    manifest = json.loads((args.pilot / "manifest_private.json").read_bytes())
    if deadline != dt.datetime.fromisoformat(manifest["deadline"]):
        raise RuntimeError("pilot deadline does not match frozen manifest")
    verified_records(args.pilot)
    infra = infrastructure(args.root, deadline)
    registry = args.root / "registered_processes.jsonl"
    with (args.root / "pilot_coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(registry, os.getpid(), "scripts.reset_core3_pilot_coordinator")
        while before(deadline) and not ready_for_pilot(args.root):
            if not infrastructure_alive(infra):
                raise RuntimeError("independent infrastructure stopped")
            time.sleep(10)
        if not before(deadline):
            return
        release_selected(args.root, deadline, infra)
        if not before(deadline) or not infrastructure_alive(infra):
            return
        for gpu, family in (("0", "qwen"), ("1", "gemma")):
            if not before(deadline) or not infrastructure_alive(infra):
                return
            cmd = [sys.executable, "-m", "scripts.reset_core3_pilot_event_run", "run", "--root", str(args.pilot),
                   "--reclaim", str(args.root), "--model", manifest["models"][family], "--family", family,
                   "--gpu", gpu, "--deadline", args.deadline, "--execute"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, RESET_ALLOW_LOCAL_MODEL="1", TRANSFORMERS_OFFLINE="1",
                       HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            spawn(cmd, env, args.root / f"pilot_launcher_{family}.log", registry, "scripts.reset_core3_pilot_event_run")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--deadline", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
