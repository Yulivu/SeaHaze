import json
from argparse import Namespace

from scripts import reset_dev3_behavior_queue as queue


def test_queue_handoff_reports_partial_and_restarts_load(tmp_path, monkeypatch):
    old = tmp_path / "old"
    old.mkdir()
    for gpu in (0, 1):
        (old / f"fallback_gpu{gpu}").mkdir()
        (old / f"fallback_launch_gpu{gpu}_private.json").write_text(json.dumps({"pid": 10 + gpu}))
    out = tmp_path / "out"
    now = [100.0]
    commands = []

    def preflight(*args, **kwargs):
        shards = out / "shards"
        shards.mkdir()
        (shards / "manifest_private.json").write_text(json.dumps(
            {"items": 2, "gpu_items": [1, 1], "quota_complete": False}))

    class Process:
        def __init__(self, fallback):
            self.pid = len(commands) + 100
            self.returncode = None if fallback else 0

        def poll(self):
            return self.returncode

        def wait(self):
            return 0

    def launch(command, **kwargs):
        commands.append(command)
        return Process("scripts.reset_gpu_bounded_load" in command)

    monkeypatch.setattr(queue.subprocess, "run", preflight)
    monkeypatch.setattr(queue, "launch", launch)
    monkeypatch.setattr(queue, "alive", lambda pid: False)
    monkeypatch.setattr(queue, "collect", lambda *a, **kw: {"stage": "fresh_behavior_report", "items": 2})
    monkeypatch.setattr(queue.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(queue.time, "sleep", lambda n: now.__setitem__(0, now[0] + n))
    queue.run(Namespace(out=out, old_load=old, accepted=tmp_path / "accepted", model=tmp_path / "model",
                        commit="commit", seconds=3))

    state = json.loads((out / "result_status.json").read_text())
    assert state["stage"] == "partial_queue_finished"
    assert state["queue_complete"] is False
    assert state["event_retry"] == state["given_methods"] == state["detector"] == "NOT_IMPLEMENTED"
    assert state["none_latest"]["items"] == 2
    assert all((old / f"fallback_gpu{gpu}" / "handoff").exists() for gpu in (0, 1))
    assert all((out / f"fallback_gpu{gpu}.handoff").exists() for gpu in (0, 1))
    assert sum("scripts.reset_fresh_behavior_run" in cmd for cmd in commands) == 2
    assert sum("scripts.reset_gpu_bounded_load" in cmd for cmd in commands) == 2


def test_status_is_private(tmp_path):
    path = tmp_path / "result_status.json"
    queue.save_status(path, {"stage": "preflight"})
    assert json.loads(path.read_text()) == {"stage": "preflight"}
    assert path.stat().st_mode & 0o077 == 0
