import json
from types import SimpleNamespace

from scripts.reset_fresh_accept_queue import run, wait_judges


def test_wait_checks_both_complete_summaries(tmp_path):
    for family in ("qwen", "gemma"):
        (tmp_path / f"launch_{family}_private.json").write_text(json.dumps(
            {"family": family, "stage": "fresh_judge_part", "pid": 3}))
        out = tmp_path / f"run_{family}"
        out.mkdir()
        (out / "summary_private.json").write_text(json.dumps({"family": family, "complete": True}))
    assert wait_judges(tmp_path, alive=lambda *args: False)
    (tmp_path / "run_qwen" / "summary_private.json").write_text('{"family":"qwen","complete":false}')
    assert not wait_judges(tmp_path, alive=lambda *args: False)


def test_incomplete_judge_never_executes_acceptance(tmp_path):
    calls = []
    assert not run(tmp_path, tmp_path, ["command"], wait=lambda root: False,
                   call=lambda *a, **k: calls.append(a))
    assert calls == []


def test_queue_executes_once_when_both_complete(tmp_path):
    calls = []
    assert run(tmp_path, tmp_path, ["command"], wait=lambda root: True,
               call=lambda *a, **k: (calls.append(a), SimpleNamespace(returncode=0))[1])
    assert len(calls) == 1
    assert json.loads((tmp_path / "summary_private.json").read_text())["status"] == "acceptance_complete"
