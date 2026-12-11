#!/usr/bin/env python3
"""Fill a GPU with a new handoff-capable synthetic load after a real task exits."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def task_alive(pid, script):
    process = Path("/proc") / str(pid)
    try:
        return ((process / "stat").read_text().split()[2] != "Z"
                and str(script).encode() in (process / "cmdline").read_bytes().split(b"\0"))
    except (OSError, IndexError):
        return False


def wait_and_run(*, pid, script, load_script, out, gpu, alive=task_alive, sleep=time.sleep, run=subprocess.run):
    """Wait for that exact process, unless a real-task handoff is requested."""
    handoff = out / "handoff"
    while alive(pid, script):
        if handoff.exists():
            return "handoff_before_load"
        sleep(1)
    if handoff.exists():
        return "handoff_before_load"
    command = [sys.executable, str(load_script), "--physical-gpu", gpu, "--allow-shared-compute",
               "--until-handoff", "--handoff-file", str(handoff)]
    result = run(command, check=False)
    return "load_handoff" if result.returncode == 0 else "load_stopped_or_failed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch-pid", type=int, required=True)
    parser.add_argument("--watch-script", type=Path, required=True)
    parser.add_argument("--load-script", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (not args.execute or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or not args.load_script.is_file() or args.out.exists()):
        raise RuntimeError("followup load configuration invalid")
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    status = wait_and_run(pid=args.watch_pid, script=args.watch_script, load_script=args.load_script,
                          out=args.out, gpu=args.gpu)
    with (args.out / "summary.json").open("x") as handle:
        json.dump({"stage": "synthetic_followup", "status": status}, handle)
    print(json.dumps({"stage": "synthetic_followup", "status": status}), flush=True)


if __name__ == "__main__":
    main()
