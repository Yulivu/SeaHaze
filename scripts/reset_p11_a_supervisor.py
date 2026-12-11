#!/usr/bin/env python3
"""Event-driven supervisor for one resumable P11 A model run."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def event(path: Path, **data) -> None:
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(path, 0o600)
        handle.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), **data}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def classify_failure(log: str, code: int) -> tuple[str, bool]:
    oom = bool(re.search(r"out of memory|outofmemoryerror", log, re.IGNORECASE))
    errors = re.findall(r"(?m)^([\w.]+(?:Error|Exception))(?::|$)", log)
    return (errors[-1] if errors else f"exit_{code}", oom)


def trailing_failures(events: list[dict]) -> tuple[str | None, int, bool]:
    if events and events[-1].get("event") == "retry_stopped":
        return None, 0, True
    failures = [entry for entry in events if entry.get("event") == "failure"]
    if not failures:
        return None, 0, False
    last = failures[-1]["error_class"]
    count = 0
    for entry in reversed(failures):
        if entry["error_class"] != last:
            break
        count += 1
    return last, count, False


def supervise(out: Path, command: list[str]) -> str:
    events_path = out / "supervisor_events.jsonl"
    entries = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
    if any(entry.get("event") == "completed" for entry in entries):
        return "completed"
    last_class, count, stopped = trailing_failures(entries)
    if stopped or count >= 3:
        return "retry_stopped"
    event(events_path, event="supervisor_started")
    while True:
        with (out / "run.log").open("ab") as log:
            os.chmod(log.name, 0o600)
            start = log.tell()
            event(events_path, event="attempt_started")
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            event(events_path, event="worker_started", pid=child.pid)
            code = child.wait()
        if code == 0:
            event(events_path, event="completed")
            return "completed"
        with (out / "run.log").open("rb") as log:
            log.seek(start)
            section = log.read().decode("utf-8", errors="replace")
        error_class, oom = classify_failure(section, code)
        count = count + 1 if error_class == last_class else 1
        last_class = error_class
        event(events_path, event="failure", error_class=error_class, exit_code=code, oom=oom)
        # This queue has only one worker. On OOM there is no smaller worker count.
        if oom or count >= 3:
            event(events_path, event="retry_stopped", error_class=error_class, oom=oom)
            return "retry_stopped"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("missing worker command")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "supervisor.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("this P11 supervisor is already running") from None
        result = supervise(args.out, command)
    print(json.dumps({"supervisor_result": result}))


if __name__ == "__main__":
    main()
