import json
import os
import shlex
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from scripts.reset_p10_queue_supervisor import (
    failure_counts,
    last_failure,
    parse_exit,
    supervise,
    wait_for_pid,
)


def test_last_failure_ignores_previous_attempt_and_detects_oom():
    log = "stage=core started\nValueError: old\nstage=core started\nRuntimeError: CUDA out of memory\n"
    assert last_failure(log, "core", 1) == ("RuntimeError", True)
    assert parse_exit("stage=core exit=1") == ("core", 1)
    with pytest.raises(ValueError):
        parse_exit("invalid")


def test_missing_exit_record_never_restarts(tmp_path):
    (tmp_path / "pipeline_pids.log").write_text("999999999\n")
    (tmp_path / "pipeline.sh").write_text("exit 0\n")
    until = datetime.now(timezone.utc) + timedelta(minutes=1)
    assert supervise(tmp_path, until) == "missing_exit_record"
    assert (tmp_path / "pipeline_pids.log").read_text() == "999999999\n"


def test_existing_report_stops_without_running(tmp_path):
    (tmp_path / "metrics.json").write_text("{}")
    until = datetime.now(timezone.utc) + timedelta(minutes=1)
    assert supervise(tmp_path, until) == "report_present"
    assert not (tmp_path / "pipeline_pids.log").exists()


def test_identical_failure_stops_after_three_attempts(tmp_path, monkeypatch):
    (tmp_path / "pipeline_pids.log").write_text("999999999\n")
    (tmp_path / "pipeline_exits.log").write_text("stage=core exit=1\n")
    (tmp_path / "pipeline.log").write_text("stage=core started\nValueError: synthetic\n")
    log = shlex.quote(str(tmp_path / "pipeline.log"))
    exits = shlex.quote(str(tmp_path / "pipeline_exits.log"))
    (tmp_path / "pipeline.sh").write_text(
        f"printf 'stage=core started\\nValueError: synthetic\\n' >> {log}\n"
        f"printf 'stage=core exit=1\\n' >> {exits}\nexit 1\n"
    )
    monkeypatch.setattr(
        "scripts.reset_p10_queue_supervisor.wait_for_pid", lambda _pid, _until: "exited"
    )
    until = datetime.now(timezone.utc) + timedelta(minutes=1)
    assert supervise(tmp_path, until) == "retry_stopped"
    events = [json.loads(line) for line in (tmp_path / "queue_supervisor_events.jsonl").read_text().splitlines()]
    assert sum(event["event"] == "failure" for event in events) == 3
    assert len((tmp_path / "pipeline_pids.log").read_text().splitlines()) == 3


def test_out_of_memory_stops_without_retry(tmp_path):
    (tmp_path / "pipeline_pids.log").write_text("999999999\n")
    (tmp_path / "pipeline_exits.log").write_text("stage=core exit=1\n")
    (tmp_path / "pipeline.log").write_text("stage=core started\nRuntimeError: CUDA out of memory\n")
    (tmp_path / "pipeline.sh").write_text("exit 0\n")
    until = datetime.now(timezone.utc) + timedelta(minutes=1)
    assert supervise(tmp_path, until) == "retry_stopped"
    assert (tmp_path / "pipeline_pids.log").read_text() == "999999999\n"


def test_repair_resets_only_the_specific_failure_budget(tmp_path):
    path = tmp_path / "events.jsonl"
    events = [
        {"event": "failure", "stage": "core", "error_class": "ValueError"},
        {"event": "failure", "stage": "dev", "error_class": "ValueError"},
        {"event": "failure_budget_reset", "stage": "core", "error_class": "ValueError"},
        {"event": "failure", "stage": "core", "error_class": "ValueError"},
    ]
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    result = failure_counts(path)
    assert result[("core", "ValueError")] == 1
    assert result[("dev", "ValueError")] == 1
    assert len(path.read_text().splitlines()) == 4


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="Linux pidfd required")
def test_pidfd_wakes_when_child_exits():
    child = subprocess.Popen(["true"])
    try:
        until = datetime.now(timezone.utc) + timedelta(seconds=10)
        assert wait_for_pid(child.pid, until) == "exited"
    finally:
        child.wait()
