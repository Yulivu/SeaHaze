#!/usr/bin/env python3
"""Launch a yieldable synthetic GPU load after 5 minutes of no GPU activity.

This watchdog is independent of any experiment result directory.  It treats a
GPU as active whenever utilization is nonzero or any compute process exists.
When a card has been continuously idle for IDLE_SECONDS, it starts the bounded
yieldable load from scripts.reset_gpu_bounded_load with --allow-shared-idle.
The load stops itself as soon as another process appears or free memory drops
below 15%; this watchdog also kills the load if it sees another compute pid on
the card.  When the load ends, a fresh five-minute idle window is required.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

IDLE_SECONDS = 300
SYNTHETIC_SECONDS = 600


def snapshot():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free,memory.total",
         "--format=csv,noheader,nounits"], text=True)
    devices = {}
    for line in rows.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            raise ValueError("unexpected nvidia-smi gpu row")
        index, util, free, total = map(int, parts)
        devices[index] = {"util": util, "free": free, "total": total}
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True)
    # Newer/older drivers differ in whether GPU index or UUID is printed; read
    # UUID separately to map compute apps to physical indices.
    uuid_rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True)
    uuid_to_index = {line.split(",")[1].strip(): int(line.split(",")[0].strip())
                     for line in uuid_rows.splitlines() if line.strip()}
    processes = {}
    for line in apps.splitlines():
        if not line.strip():
            continue
        uuid, pid = (part.strip() for part in line.split(","))
        index = uuid_to_index.get(uuid)
        if index is not None:
            processes.setdefault(index, set()).add(int(pid))
    return devices, processes


def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def run(root: Path, seconds: int, idle_seconds: int = IDLE_SECONDS):
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "idle_status.json"
    pause_path = root / "pause_idle"
    idle_since = {0: None, 1: None}
    workers = {0: None, 1: None}
    launches = {0: 0, 1: 0}
    start = time.monotonic()
    forever = seconds <= 0
    previous_handlers = {sig: signal.signal(sig, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
                         for sig in (signal.SIGTERM, signal.SIGINT)}

    def publish():
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "updated_epoch": time.time(),
            "elapsed_seconds": int(time.monotonic() - start),
            "idle_seconds_required": idle_seconds,
            "idle_for": {str(gpu): (None if since is None else int(time.monotonic() - since))
                         for gpu, since in idle_since.items()},
            "workers": {str(gpu): (proc.pid if proc is not None and proc.poll() is None else None)
                        for gpu, proc in workers.items()},
            "launches": {str(gpu): count for gpu, count in launches.items()},
            "paused": pause_path.exists(),
        }, sort_keys=True) + "\n")
        os.replace(tmp, status_path)

    log_path = root / "idle_watch.log"
    try:
        while forever or time.monotonic() - start < seconds:
            now = time.monotonic()
            if pause_path.exists():
                # A real experiment is being launched or is running.  Never
                # compete with it; remain armed but add no synthetic load.
                for gpu in (0, 1):
                    stop(workers[gpu])
                    workers[gpu] = None
                    idle_since[gpu] = None
                publish()
                time.sleep(2)
                continue
            try:
                devices, processes = snapshot()
                if set(devices) != {0, 1}:
                    raise ValueError("GPU inventory mismatch")
            except Exception as exc:  # fail closed: never add load when status is unknown
                devices, processes = {}, {}
                with log_path.open("a") as log:
                    log.write(f"{time.time():.0f} snapshot_failed {type(exc).__name__}\n")
            for gpu in (0, 1):
                proc = workers[gpu]
                if proc is not None and proc.poll() is not None:
                    workers[gpu] = proc = None
                    idle_since[gpu] = None
                if proc is not None:
                    info = devices.get(gpu)
                    pids = processes.get(gpu, set())
                    others = pids - {proc.pid}
                    low_memory = (info is None or info["total"] <= 0
                                  or info["free"] / info["total"] < 0.15)
                    # Keep running only while the load is the sole compute process
                    # and at least 15% memory remains.  Any foreign pid, unknown
                    # inventory, or memory pressure yields immediately.
                    if others or low_memory:
                        stop(proc)
                        workers[gpu] = proc = None
                        idle_since[gpu] = None
                    continue
                info = devices.get(gpu)
                pids = processes.get(gpu, set())
                active = info is None or info["util"] > 0 or bool(pids)
                if active:
                    idle_since[gpu] = None
                    continue
                if idle_since[gpu] is None:
                    idle_since[gpu] = now
                if now - idle_since[gpu] >= idle_seconds:
                    command = [sys.executable, "-u", "-m", "scripts.reset_gpu_bounded_load",
                               "--physical-gpu", str(gpu), "--allow-shared-idle",
                               "--seconds", str(SYNTHETIC_SECONDS)]
                    workers[gpu] = subprocess.Popen(
                        command, cwd=Path.cwd(),
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                        stdin=subprocess.DEVNULL,
                        stdout=(root / f"idle_synthetic_gpu{gpu}.log").open("a"),
                        stderr=subprocess.STDOUT, start_new_session=True)
                    launches[gpu] += 1
                    idle_since[gpu] = None
                    with log_path.open("a") as log:
                        log.write(f"{time.time():.0f} launched gpu{gpu} pid={workers[gpu].pid}\n")
            publish()
            time.sleep(2)
    finally:
        for proc in workers.values():
            stop(proc)
        publish()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=0,
                        help="0 = run forever (default); positive = bounded seconds")
    parser.add_argument("--idle-seconds", type=int, default=IDLE_SECONDS)
    args = parser.parse_args()
    if args.seconds < 0 or args.idle_seconds < 10:
        parser.error("invalid duration")
    run(args.root, args.seconds, args.idle_seconds)


if __name__ == "__main__":
    main()
