#!/usr/bin/env python3
"""Supervise the existing P10 one-off queue without touching its artifacts."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import select
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def append_line(path: Path, value: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(path, 0o600)
        handle.write(value + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def append_event(path: Path, **values) -> None:
    append_line(path, json.dumps({"time": datetime.now(timezone.utc).isoformat(), **values}))


def read_nonempty(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def last_failure(log: str, stage: str, code: int) -> tuple[str, bool]:
    """Classify the latest attempt without copying error text to supervisor logs."""
    marker = f"stage={stage} started"
    section = log.rsplit(marker, 1)[-1]
    oom = bool(re.search(r"out of memory|outofmemoryerror", section, re.IGNORECASE))
    errors = re.findall(r"(?m)^([\w.]+(?:Error|Exception))(?::|$)", section)
    return (errors[-1] if errors else f"exit_{code}", oom)


def wait_for_pid(pid: int, until: datetime) -> str:
    """Wait for a specific process exit using Linux pidfd, not a polling loop."""
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return "exited"
    try:
        remaining = max(0.0, (until - datetime.now(timezone.utc)).total_seconds())
        poller = select.poll()
        poller.register(fd, select.POLLIN | select.POLLHUP)
        return "exited" if poller.poll(int(remaining * 1000)) else "deadline"
    finally:
        os.close(fd)


def queue_command_is_live(pid: int, pipeline: Path) -> bool:
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return str(pipeline).encode() in args


def parse_exit(line: str) -> tuple[str, int]:
    match = re.fullmatch(r"stage=(\w+) exit=(\d+)", line)
    if not match:
        raise ValueError("invalid pipeline exit record")
    return match.group(1), int(match.group(2))


def failure_counts(events_path: Path) -> Counter:
    """Honor explicit, append-only retry resets after a diagnosed repair."""
    failures = Counter()
    for line in read_nonempty(events_path):
        event = json.loads(line)
        key = (event.get("stage"), event.get("error_class"))
        if event.get("event") == "failure":
            failures[key] += 1
        elif event.get("event") == "failure_budget_reset":
            failures.pop(key, None)
    return failures


def supervise(out: Path, until: datetime) -> str:
    pipeline = out / "pipeline.sh"
    pids_path = out / "pipeline_pids.log"
    exits_path = out / "pipeline_exits.log"
    events_path = out / "queue_supervisor_events.jsonl"
    failures = failure_counts(events_path)
    append_event(events_path, event="supervisor_started", until=until.isoformat())
    while datetime.now(timezone.utc) < until:
        if (out / "metrics.json").exists():
            append_event(events_path, event="report_present")
            return "report_present"
        pids = read_nonempty(pids_path)
        exits = read_nonempty(exits_path)
        if not pids:
            append_event(events_path, event="missing_pipeline_pid")
            return "missing_pipeline_pid"
        pid = int(pids[-1])
        if queue_command_is_live(pid, pipeline):
            append_event(events_path, event="watching_pipeline", pid=pid)
            if wait_for_pid(pid, until) == "deadline":
                append_event(events_path, event="deadline_reached")
                return "deadline_reached"
            continue
        # A missing exit record could mean an orphaned model process. Never restart blindly.
        if len(exits) != len(pids):
            append_event(events_path, event="missing_exit_record", pid=pid)
            return "missing_exit_record"
        stage, code = parse_exit(exits[-1])
        if code == 0:
            append_event(events_path, event="missing_report_after_success")
            return "missing_report_after_success"
        if not pipeline.is_file():
            append_event(events_path, event="missing_pipeline_script")
            return "missing_pipeline_script"
        error_class, oom = last_failure((out / "pipeline.log").read_text(errors="replace"), stage, code)
        key = (stage, error_class)
        failures[key] += 1
        append_event(events_path, event="failure", stage=stage, error_class=error_class, exit_code=code)
        if oom or failures[key] >= 3:
            append_event(events_path, event="retry_stopped", stage=stage, oom=oom)
            return "retry_stopped"
        # Re-check the PID list before launching in case another operator resumed it.
        if read_nonempty(pids_path) != pids:
            continue
        with (out / "pipeline.log").open("ab") as log:
            child = subprocess.Popen(
                ["bash", str(pipeline)], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        append_line(pids_path, str(child.pid))
        append_event(events_path, event="pipeline_resumed", stage=stage, pid=child.pid)
        if wait_for_pid(child.pid, until) == "deadline":
            append_event(events_path, event="deadline_reached")
            return "deadline_reached"
        child.wait()
    append_event(events_path, event="deadline_reached")
    return "deadline_reached"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--until", required=True, help="ISO timestamp with UTC offset")
    args = parser.parse_args()
    until = datetime.fromisoformat(args.until)
    if until.tzinfo is None:
        raise ValueError("deadline must include a timezone offset")
    with (args.out / "queue_supervisor.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("queue supervisor already running") from None
        result = supervise(args.out, until.astimezone(timezone.utc))
    print(json.dumps({"supervisor_result": result}))


if __name__ == "__main__":
    main()
