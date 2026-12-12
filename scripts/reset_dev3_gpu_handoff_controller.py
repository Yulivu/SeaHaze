#!/usr/bin/env python3
"""Temporarily hand a live dev3 given shard to a free GPU and resume its queue."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def cmdline(pid):
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return []


def alive(pid):
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
        return stat[stat.rfind(")") + 2:].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def identity(pid, module, marker):
    parts = cmdline(pid)
    return module.encode() in parts and str(marker).encode() in parts


def writer_identity(pid, script, evidence):
    parts = cmdline(pid)
    return (len(parts) > 1 and parts[1] == str(script).encode()
            and str(evidence).encode() in parts)


def sentry(args):
    while alive(args.controller):
        time.sleep(2)
    # A controller crash must not leave a GPU1 writer racing the old supervisor.
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        pid = int(process.name)
        if writer_identity(pid, args.handoff_script, args.evidence) and os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(120):
                if not alive(pid):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("GPU1 writer did not stop; supervisor remains paused")
    if identity(args.supervisor, "scripts.reset_dev3_complete_queue", args.root):
        os.kill(args.supervisor, signal.SIGCONT)


def run(args):
    root = args.root
    state = json.loads((root / "result_status.json").read_bytes())
    if (state.get("stage") != "given_eight"
            or state.get("workers_complete", {}).get("given_gpu1") != 0
            or state.get("workers", {}).get("given_gpu0", {}).get("pid") != args.worker
            or not identity(args.supervisor, "scripts.reset_dev3_complete_queue", root)
            or not identity(args.worker, "scripts.reset_dev3_given_run", root / "given_gpu0")
            or os.getpgid(args.worker) != args.worker):
        raise RuntimeError("live queue identity or stage mismatch")
    if args.evidence.exists() or args.launch.exists():
        raise RuntimeError("handoff already claimed")
    os.umask(0o077)
    with args.launch.open("x") as handle:
        json.dump({"controller": os.getpid(), "supervisor": args.supervisor, "old_worker": args.worker,
                   "destination_gpu": 1, "handoff_commit": args.handoff_commit}, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    sentry_command = [sys.executable, __file__, "sentry", "--root", str(root),
                      "--controller", str(os.getpid()), "--supervisor", str(args.supervisor),
                      "--handoff-script", str(args.handoff_script), "--evidence", str(args.evidence)]
    with args.sentry_log.open("x") as log:
        subprocess.Popen(sentry_command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    try:
        os.kill(args.supervisor, signal.SIGSTOP)
        os.killpg(args.worker, signal.SIGTERM)
        for _ in range(120):
            if not alive(args.worker):
                break
            time.sleep(1)
        else:
            raise RuntimeError("old given worker did not stop")
        command = [sys.executable, str(args.handoff_script), "--given", str(root / "given_gpu0"),
                   "--model", str(args.model), "--evidence", str(args.evidence), "--gpu", "1",
                   "--source-gpu", "0", "--code-commit", args.code_commit,
                   "--handoff-commit", args.handoff_commit]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", RESET_ALLOW_LOCAL_MODEL="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   PYTHONUNBUFFERED="1")
        with args.worker_log.open("x") as output:
            worker = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            result = worker.wait()
        print(json.dumps({"handoff_exit": result, "worker_pid": worker.pid}), flush=True)
        return result
    finally:
        if identity(args.supervisor, "scripts.reset_dev3_complete_queue", root):
            os.kill(args.supervisor, signal.SIGCONT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "sentry"))
    for name in ("root", "handoff-script", "evidence"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--supervisor", type=int, required=True)
    parser.add_argument("--controller", type=int)
    parser.add_argument("--worker", type=int)
    for name in ("model", "launch", "sentry-log", "worker-log"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--code-commit")
    parser.add_argument("--handoff-commit")
    args = parser.parse_args()
    if args.mode == "sentry":
        sentry(args)
    else:
        sys.exit(run(args))


if __name__ == "__main__":
    main()
