#!/usr/bin/env python3
"""Run one GPU job while enforcing the P0b Supplement 12 GPU0 stop rule."""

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


def _gpu_memory() -> dict[str, int]:
    output = _run_nvidia_smi(
        ["--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"]
    )
    values = {}
    for line in output.splitlines():
        uuid, memory = (part.strip() for part in line.split(",", 1))
        values[uuid] = int(memory)
    if GPU0_UUID not in values or GPU1_UUID not in values:
        raise RuntimeError("expected B300 GPU0/GPU1 UUIDs are not both present")
    return values


def _gpu_apps() -> dict[str, tuple[str, ...]]:
    output = _run_nvidia_smi(
        [
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    grouped: dict[str, list[str]] = {GPU0_UUID: [], GPU1_UUID: []}
    for line in output.splitlines():
        if not line.strip():
            continue
        uuid = line.split(",", 1)[0].strip()
        if uuid in grouped:
            grouped[uuid].append(line.strip())
    return {key: tuple(value) for key, value in grouped.items()}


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

    before_memory = _gpu_memory()
    before_apps = _gpu_apps()
    if before_memory[GPU1_UUID] != 0 or before_apps[GPU1_UUID]:
        raise RuntimeError("GPU1 is not idle; refusing to start")
    print(
        f"GPU0 baseline: memory_used_mib={before_memory[GPU0_UUID]} apps={before_apps[GPU0_UUID]}",
        flush=True,
    )
    with args.log.open("a", encoding="utf-8") as log:
        os.chmod(args.log, 0o600)
        log.write(
            f"baseline gpu0_mib={before_memory[GPU0_UUID]} gpu0_apps={before_apps[GPU0_UUID]!r} "
            f"gpu1_mib={before_memory[GPU1_UUID]}\n"
        )
        log.flush()

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = GPU1_UUID
        env["PYTHONUNBUFFERED"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        process = subprocess.Popen(command, env=env, start_new_session=True)
        gpu0_changed = False
        try:
            while process.poll() is None:
                time.sleep(POLL_SECONDS)
                memory = _gpu_memory()
                apps = _gpu_apps()
                if memory[GPU0_UUID] != before_memory[GPU0_UUID] or apps[GPU0_UUID] != before_apps[GPU0_UUID]:
                    gpu0_changed = True
                    log.write(
                        f"GPU0_CHANGE memory_mib={memory[GPU0_UUID]} apps={apps[GPU0_UUID]!r}\n"
                    )
                    log.flush()
                    _terminate_group(process)
                    break
            return_code = process.wait()
        finally:
            if process.poll() is None:
                _terminate_group(process)
        if gpu0_changed:
            print("GPU0 changed: child stopped; entire screening run must stop", flush=True)
            return 86
        if return_code != 0:
            print(f"child exited with status {return_code}", flush=True)
            return return_code

        release_deadline = time.monotonic() + 60
        while time.monotonic() < release_deadline:
            memory = _gpu_memory()
            apps = _gpu_apps()
            if memory[GPU0_UUID] != before_memory[GPU0_UUID] or apps[GPU0_UUID] != before_apps[GPU0_UUID]:
                log.write(f"GPU0_CHANGE_AFTER_CHILD memory_mib={memory[GPU0_UUID]} apps={apps[GPU0_UUID]!r}\n")
                log.flush()
                print("GPU0 changed after child; entire screening run must stop", flush=True)
                return 86
            if memory[GPU1_UUID] == 0 and not apps[GPU1_UUID]:
                print("GPU1 released; GPU0 baseline unchanged", flush=True)
                return 0
            time.sleep(POLL_SECONDS)
        print("GPU1 did not release within 60 seconds; refusing another GPU process", flush=True)
        return 87


if __name__ == "__main__":
    raise SystemExit(main())
