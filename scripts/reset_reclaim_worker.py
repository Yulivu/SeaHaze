#!/usr/bin/env python3
"""One deadline-bound judge worker with owned synthetic fallback.

Only the agreement-aware rejudgment is currently implemented by this worker;
later scientific tasks are not silently represented as queued.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts.reset_reclaim_watch import eligible_process, process_start


def register(registry, pid, module):
    entry = {"pid": pid, "start": process_start(pid), "module": module}
    if not eligible_process(entry):
        raise RuntimeError("owned session identity could not be verified")
    with registry.open("a", encoding="utf8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(json.dumps(entry) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return entry


def private_create(path, value):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def spawn(command, env, log, registry, module):
    fd = os.open(log, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as handle:
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    try:
        register(registry, process.pid, module)
    except Exception:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        raise
    return process


def alive(entry):
    if not eligible_process(entry):
        return False
    try:
        stat = (Path('/proc') / str(entry['pid']) / 'stat').read_text()
        return stat[stat.rfind(')') + 2:].split()[0] != 'Z'
    except OSError:
        return False


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or os.getpid() != os.getpgrp():
        raise RuntimeError("deadline and worker session must be explicit")
    root = args.root
    registry = root / "registered_processes.jsonl"
    register(registry, os.getpid(), "scripts.reset_reclaim_worker")
    entry = json.loads(args.original_load.read_bytes())
    if entry.get("gpu") != int(args.gpu):
        raise ValueError("old load GPU mismatch")
    pid = entry["pid"]
    old = {"pid": pid, "start": process_start(pid), "module": "scripts.reset_gpu_bounded_load"}
    if not eligible_process(old):
        raise RuntimeError("original synthetic process identity mismatch")
    fd = os.open(args.original_handoff, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    for _ in range(90):
        if not alive(old):
            break
        time.sleep(1)
    else:
        raise RuntimeError("original synthetic process did not yield")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, RESET_ALLOW_LOCAL_MODEL="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    state_dir = root / f"worker_gpu{args.gpu}"
    state_dir.mkdir(mode=0o700, exist_ok=False)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    active = None
    try:
        batch = args.batch
        for attempt in range(3):
            if dt.datetime.now(dt.timezone.utc) >= deadline:
                return
            log = state_dir / f"judge_{attempt}.log"
            cmd = [sys.executable, "-m", "scripts.reset_active_rejudge", "judge", "--out", str(args.out),
                   "--model", str(args.model), "--family", args.family, "--gpu", args.gpu,
                   "--batch", str(batch), "--gpu-memory-utilization", "0.35", "--execute"]
            active = spawn(cmd, env, log, registry, "scripts.reset_active_rejudge")
            code = active.wait()
            active = None
            if code == 0:
                private_create(state_dir / "judge_complete.json", {"family": args.family, "complete": True})
                private_create(root / f"publish_request_rejudge_{args.family}.json",
                               {"paths": [str(args.out / args.family), str(args.out / "manifest_private.json"),
                                          str(args.out / "jobs_private.json")]})
                break
            text = log.read_text(encoding="utf8", errors="replace")
            if "out of memory" in text.lower() or "cuda oom" in text.lower():
                batch = max(1, batch // 2)
            time.sleep(15)
        else:
            private_create(state_dir / "judge_failed.json", {"family": args.family, "attempts": 3})
        for attempt in range(10000):
            if dt.datetime.now(dt.timezone.utc) >= deadline:
                return
            handoff = state_dir / f"fallback_{attempt}.handoff"
            cmd = [sys.executable, "-m", "scripts.reset_gpu_bounded_load", "--physical-gpu", args.gpu,
                   "--allow-shared-idle", "--until-handoff", "--handoff-file", str(handoff)]
            active = spawn(cmd, env, state_dir / f"fallback_{attempt}.log", registry,
                           "scripts.reset_gpu_bounded_load")
            active.wait()
            active = None
            time.sleep(30)
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "model", "original-load", "original-handoff"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--family", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--batch", type=int, default=32)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
