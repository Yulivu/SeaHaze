import json
import sys

from scripts.reset_p11_a_supervisor import classify_failure, supervise


def test_three_identical_failures_stop_and_do_not_restart(tmp_path):
    command = [sys.executable, "-c", "raise ValueError('synthetic')"]
    assert supervise(tmp_path, command) == "retry_stopped"
    path = tmp_path / "supervisor_events.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["error_class"] for e in entries if e["event"] == "failure"] == ["ValueError"] * 3
    previous = path.read_text()
    assert supervise(tmp_path, command) == "retry_stopped"
    assert path.read_text() == previous


def test_oom_stops_single_worker_and_success_is_final(tmp_path):
    oom_dir = tmp_path / "oom"
    oom_dir.mkdir()
    command = [sys.executable, "-c", "raise RuntimeError('out of memory')"]
    assert supervise(oom_dir, command) == "retry_stopped"
    entries = [json.loads(line) for line in (oom_dir / "supervisor_events.jsonl").read_text().splitlines()]
    assert sum(e["event"] == "failure" for e in entries) == 1
    assert classify_failure("RuntimeError: out of memory\n", 1) == ("RuntimeError", True)
    done_dir = tmp_path / "done"
    done_dir.mkdir()
    assert supervise(done_dir, [sys.executable, "-c", "pass"]) == "completed"
    assert supervise(done_dir, [sys.executable, "-c", "raise ValueError()"]) == "completed"
