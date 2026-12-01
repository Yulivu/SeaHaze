#!/usr/bin/env python3
"""Persistent one-queue runner for Supplement 26."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

MAX_TRY = 2


def save(path: Path, value: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def finished(item: dict) -> bool:
    return Path(item["done"]).exists() or Path(item["dead"]).exists()


def run(item: dict, lock_fd: int, tries: int, beat: Path, hang: int) -> int:
    started = last = time.time()
    log_path = Path(item["name"] + ".log")
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            item["cmd"],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(lock_fd,),
        )
        while True:
            try:
                return process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
            times = [
                os.path.getmtime(path)
                for value in item["watch"]
                if (path := Path(value)).exists()
            ]
            last = max([last, *[value for value in times if value > started]])
            save(
                beat,
                {
                    "time": time.time(),
                    "item": item["name"],
                    "pid": process.pid,
                    "try": tries,
                    "idle_seconds": int(time.time() - last),
                },
            )
            if time.time() - last > hang:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                return -999


def main(argv: list[str]) -> int:
    if len(argv) != 6:
        raise SystemExit(
            "usage: s26_queue.py QUEUE STATE LOCK BEAT HANG"
        )
    queue_path, state_path, lock_path, beat_path = map(Path, argv[1:5])
    hang = int(argv[5])
    if hang <= 0:
        raise ValueError("HANG must be positive")

    lock = lock_path.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    os.set_inheritable(lock.fileno(), True)

    while True:
        items = json.loads(queue_path.read_text(encoding="utf-8"))
        state = load_state(state_path)
        by_name = {item["name"]: item for item in items}
        if items and all(finished(item) for item in items):
            save(beat_path, {"time": time.time(), "item": "ALL_DONE"})
            return 0

        pick = None
        for item in items:
            if finished(item):
                continue
            if not all(Path(path).exists() for path in item["ready"]):
                continue
            if not all(finished(by_name[name]) for name in item["after"]):
                continue
            pick = item
            break

        if pick is None:
            save(beat_path, {"time": time.time(), "item": "NOTHING_READY"})
            time.sleep(60)
            continue

        tries = int(state.get(pick["name"], 0)) + 1
        if tries > MAX_TRY:
            Path(pick["dead"]).touch()
            continue
        state[pick["name"]] = tries
        save(state_path, state)

        return_code = -998
        try:
            return_code = run(pick, lock.fileno(), tries, beat_path, hang)
        except Exception as error:
            with Path(pick["name"] + ".log").open("a", encoding="utf-8") as log:
                log.write(f"RUNNER ERROR {error!r}\n")

        if not Path(pick["done"]).exists():
            with Path(pick["name"] + ".log").open("a", encoding="utf-8") as log:
                log.write(f"NOT DONE rc={return_code} try={tries}\n")
            if tries >= MAX_TRY:
                Path(pick["dead"]).touch()
            time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
