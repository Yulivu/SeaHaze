#!/usr/bin/env python3
"""Wait for both fresh judges, then execute the committed CPU acceptance gate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_fresh_judge_stream import producer_alive


def wait_judges(root, *, alive=producer_alive, sleep=time.sleep):
    launches = {}
    for family in ("qwen", "gemma"):
        launch = json.loads((root / f"launch_{family}_private.json").read_bytes())
        if launch.get("family") != family or launch.get("stage") != "fresh_judge_part":
            raise ValueError("invalid judge launch provenance")
        launches[family] = launch
    while any(alive(item["pid"], root / "scripts/reset_fresh_judge_stream.py") for item in launches.values()):
        sleep(2)
    for family in launches:
        path = root / f"run_{family}" / "summary_private.json"
        if not path.exists():
            return False
        data = json.loads(path.read_bytes())
        if data.get("family") != family or data.get("complete") is not True:
            return False
    return True


def run(root, queue, command, *, wait=wait_judges, call=subprocess.run):
    if not wait(root):
        private_write(queue / "summary_private.json", {"stage": "cpu_accept_queue", "status": "judges_incomplete"})
        return False
    result = call(command, check=False)
    status = "acceptance_complete" if result.returncode == 0 else "acceptance_failed"
    private_write(queue / "summary_private.json", {"stage": "cpu_accept_queue", "status": status,
                  "returncode": result.returncode})
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "queue", "code-root", "source", "ids", "qwen-model", "gemma-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute or args.queue.exists() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("fresh CPU acceptance queue configuration invalid")
    if (args.root / "accepted").exists():
        raise RuntimeError("fresh accepted output already exists")
    os.umask(0o077)
    args.queue.mkdir(mode=0o700)
    private_write(args.queue / "manifest_private.json", {"stage": "cpu_accept_queue", "root": str(args.root)})
    command = [sys.executable, str(args.code_root / "scripts/reset_fresh_full_accept.py"),
               "--generation", str(args.root / "run"), "--qwen", str(args.root / "run_qwen"),
               "--gemma", str(args.root / "run_gemma"), "--source", str(args.source), "--ids", str(args.ids),
               "--plan", str(args.root / "plan_verified"), "--out", str(args.root / "accepted"),
               "--qwen-model", str(args.qwen_model), "--gemma-model", str(args.gemma_model)]
    okay = run(args.root, args.queue, command)
    print(json.dumps({"stage": "cpu_accept_queue", "acceptance_complete": okay}), flush=True)


if __name__ == "__main__":
    main()
