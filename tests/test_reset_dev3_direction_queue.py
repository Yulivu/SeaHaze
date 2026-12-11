import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import reset_dev3_direction_queue as queue
from scripts import reset_dev3_given_report


@pytest.mark.parametrize("given_success", [True, False])
def test_queue_continues_to_detector_even_if_given_fails(tmp_path, monkeypatch, given_success):
    state = {"stage": "synthetic_fallback_until_deadline", "gpus": {str(g): {"state": "complete"} for g in (0, 1)},
             "none_latest": {"stage": "fresh_behavior_report"}}
    (tmp_path / "result_status.json").write_text(json.dumps(state))
    now = [100.0]
    commands = []

    class Process:
        pid = 123

        def __init__(self, code):
            self.code = code

        def wait(self, timeout=None):
            return self.code

        def poll(self):
            return None

    def launch(command, **kwargs):
        commands.append(command)
        if "scripts.reset_dev3_given_run" in command:
            if not given_success:
                return Process(7)
            out = Path(command[command.index("--out") + 1])
            out.mkdir(exist_ok=True)
            (out / "selection_manifest_private.json").write_text(json.dumps({"changed_eligible": 2}))
            return Process(0)
        if "scripts.reset_dev3_detector_run" in command:
            out = Path(command[command.index("--out") + 1])
            out.mkdir(exist_ok=True)
            (out / "summary_private.json").write_text(json.dumps({"focus_counts": {"all": {"changed_total": 1}}}))
        return Process(0)

    monkeypatch.setattr(queue, "launch", launch)
    monkeypatch.setattr(queue, "wait_old", lambda pid: None)
    monkeypatch.setattr(queue, "alive", lambda pid: False)
    monkeypatch.setattr(queue.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(queue.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(queue.time, "sleep", lambda n: now.__setitem__(0, now[0] + n))
    monkeypatch.setattr(reset_dev3_given_report, "collect", lambda **kwargs: {"status": "complete"})
    args = Namespace(previous_root=tmp_path, previous_pid=42, items=tmp_path / "items", model=tmp_path / "qwen",
                     gemma_model=tmp_path / "gemma", code_commit="abc", phrase_table=tmp_path / "phrases", seconds=2)
    queue.run(args)
    result = json.loads((tmp_path / "result_status.json").read_text())
    assert result["stage"] == "direction_queue_finished"
    assert result["queue_complete"] is False and result["event_retry"] == "NOT_IMPLEMENTED"
    assert result["detector"]["status"] == "complete"
    assert result["detector"]["focus_counts"]["all"]["changed_total"] == 2
    assert result["given_methods"]["status"] == ("complete" if given_success else "failed")
    assert result["relevance"]["status"] == ("complete" if given_success else "skipped_given_failed")
    assert sum("scripts.reset_dev3_detector_run" in cmd for cmd in commands) == 2
