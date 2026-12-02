#!/usr/bin/env python3
"""Run one GPU1 job, record the GPU0 baseline, and verify GPU1 is released."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path

GPU0_UUID = "GPU-20d6dee7-e36a-0516-e3a1-59e9d0b9f550"
GPU1_UUID = "GPU-95f7bed8-be93-501d-b266-59504ed186d8"
POLL_SECONDS = 2.0


def _run_nvidia_smi(query: list[str]) -> str:
    result = subprocess.run(["nvidia-smi", *query], text=True, capture_output=True, check=True)
    return result.stdout.strip()


def _gpu0_baseline_mib() -> int:
    output = _run_nvidia_smi([f"--id={GPU0_UUID}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(output.splitlines()[0].strip())


def _gpu1_status() -> tuple[int, tuple[str, ...]]:
    memory_output = _run_nvidia_smi([f"--id={GPU1_UUID}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    app_output = _run_nvidia_smi(
        [
            f"--id={GPU1_UUID}",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    apps = tuple(line.strip() for line in app_output.splitlines() if line.strip())
    return int(memory_output.splitlines()[0].strip()), apps


def _terminate_group(process: subprocess.Popen, *, force: bool = False) -> None:
    if process.poll() is not None:
        return
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    if not force:
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            _terminate_group(process, force=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a child command is required after --")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)

    gpu0_baseline = _gpu0_baseline_mib()
    gpu1_memory, gpu1_apps = _gpu1_status()
    if gpu1_memory != 0 or gpu1_apps:
        raise RuntimeError("GPU1 is not idle; refusing to start")
    print(f"GPU0 baseline recorded once: memory_used_mib={gpu0_baseline}", flush=True)
    with args.log.open("a", encoding="utf-8") as log:
        os.chmod(args.log, 0o600)
        log.write(f"baseline gpu0_mib={gpu0_baseline} gpu1_mib={gpu1_memory} gpu1_apps={gpu1_apps!r}\n")
        log.flush()

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = GPU1_UUID
        env["PYTHONUNBUFFERED"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        process = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            return_code = process.wait()
        finally:
            if process.poll() is None:
                _terminate_group(process)
        release_deadline = time.monotonic() + 60
        while time.monotonic() < release_deadline:
            memory, apps = _gpu1_status()
            if memory == 0 and not apps:
                print("GPU1 released; GPU0 was not used", flush=True)
                if return_code != 0:
                    print(f"child exited with status {return_code}", flush=True)
                    return return_code
                return 0
            time.sleep(POLL_SECONDS)
        print("GPU1 did not release within 60 seconds; refusing another GPU process", flush=True)
        return 87


if __name__ == "__main__":
    raise SystemExit(main())
