#!/usr/bin/env python3
"""Run one C-stage GPU1 process and stop it if the GPU0 snapshot changes."""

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


def _nvidia_smi(query: list[str]) -> str:
    result = subprocess.run(["nvidia-smi", *query], text=True, capture_output=True, check=True)
    return result.stdout.strip()


def _gpu_status(uuid: str) -> tuple[int, tuple[str, ...]]:
    memory = _nvidia_smi([f"--id={uuid}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    apps_output = _nvidia_smi(
        [
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    apps = tuple(
        line.strip() for line in apps_output.splitlines() if line.strip() and line.split(",", 1)[0].strip() == uuid
    )
    return int(memory.splitlines()[0].strip()), apps


def gpu0_changed(baseline: tuple[int, tuple[str, ...]], current: tuple[int, tuple[str, ...]]) -> bool:
    return current != baseline


def _terminate_group(process: subprocess.Popen, *, force: bool = False) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        return
    if not force:
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            _terminate_group(process, force=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a child command is required after --")

    os.umask(0o077)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    gpu0_baseline = _gpu_status(GPU0_UUID)
    gpu1_memory, gpu1_apps = _gpu_status(GPU1_UUID)
    if gpu1_memory != 0 or gpu1_apps:
        raise RuntimeError("GPU1 is not idle; refusing to start")

    print(f"GPU0 baseline: memory_used_mib={gpu0_baseline[0]} apps={gpu0_baseline[1]!r}", flush=True)
    with args.log.open("a", encoding="utf-8") as log:
        os.chmod(args.log, 0o600)
        log.write(f"baseline gpu0={gpu0_baseline!r} gpu1_mib={gpu1_memory} gpu1_apps={gpu1_apps!r}\n")
        log.flush()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = GPU1_UUID
        env["PYTHONUNBUFFERED"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        process = subprocess.Popen(command, env=env, start_new_session=True, stdout=log, stderr=log)
        return_code = None
        try:
            while return_code is None:
                try:
                    return_code = process.wait(timeout=POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    current = _gpu_status(GPU0_UUID)
                    if gpu0_changed(gpu0_baseline, current):
                        log.write(f"GPU0 changed; stopping child baseline={gpu0_baseline!r} current={current!r}\n")
                        log.flush()
                        print("GPU0 status changed; stopping the GPU1 job", flush=True)
                        _terminate_group(process)
                        process.wait()
                        return_code = 86
            current = _gpu_status(GPU0_UUID)
            if gpu0_changed(gpu0_baseline, current):
                log.write(f"GPU0 changed at child exit baseline={gpu0_baseline!r} current={current!r}\n")
                log.flush()
                return_code = 86
        except Exception:
            if process.poll() is None:
                _terminate_group(process)
            raise
        finally:
            if process.poll() is None:
                _terminate_group(process)

        release_deadline = time.monotonic() + 60
        while time.monotonic() < release_deadline:
            memory, apps = _gpu_status(GPU1_UUID)
            if memory == 0 and not apps:
                print("GPU1 released", flush=True)
                if return_code != 0:
                    print(f"child exited with status {return_code}", flush=True)
                    return int(return_code)
                return 0
            time.sleep(POLL_SECONDS)
        print("GPU1 did not release within 60 seconds; refusing another GPU process", flush=True)
        return 87


if __name__ == "__main__":
    raise SystemExit(main())
