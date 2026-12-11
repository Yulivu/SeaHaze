import json
from types import SimpleNamespace

import pytest

from scripts.reset_p7_generate_updates import completed_updates, ensure_preload_capacity, generate_checkpoints
from seahaze.reset.core_p7_updates import collect_requests
from tests.test_reset_p7_core_updates import candidate


class Provider:
    config = SimpleNamespace(chat_template_kwargs={"enable_thinking": False})

    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def generate(self, jobs, *, max_new_tokens, seed):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("synthetic interruption")
        assert len(jobs) == 1 and max_new_tokens == 64
        return [SimpleNamespace(text="newword instead", output_tokens=3)]


def test_resume_preserves_partial_files_and_does_not_repeat_completed_updates(tmp_path):
    items = [candidate("first", "history-a"), candidate("second", "history-b")]
    partial = tmp_path / "000000.0000.json"
    partial.write_text("{")
    with pytest.raises(RuntimeError, match="interruption"):
        generate_checkpoints(items, Provider(fail_on=2), tmp_path, max_attempts=2, seed=7, check_gpu=lambda: None)
    assert partial.read_text() == "{"
    assert len(completed_updates(tmp_path, sorted(collect_requests(items)))) == 1
    provider = Provider()
    output, summary = generate_checkpoints(items, provider, tmp_path, max_attempts=2, seed=7, check_gpu=lambda: None)
    assert provider.calls == 1 and summary["model_calls"] == 2 and len(output) == 2
    assert partial.read_text() == "{"
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_wrong_checkpoint_identity_stops_before_model_call(tmp_path):
    items = [candidate()]
    (tmp_path / "000000.0000.json").write_text(json.dumps({"key_private": ["wrong", "key"], "result_private": {}}))
    provider = Provider()
    with pytest.raises(ValueError, match="provenance"):
        generate_checkpoints(items, provider, tmp_path, max_attempts=2, seed=7, check_gpu=lambda: None)
    assert provider.calls == 0


def test_preload_budget_keeps_physical_headroom(monkeypatch):
    from scripts import reset_p7_generate_updates as module

    monkeypatch.setattr(module.subprocess, "check_output", lambda *_args, **_kwargs: "1000, 950")
    ensure_preload_capacity("0", 0.8)
    monkeypatch.setattr(module.subprocess, "check_output", lambda *_args, **_kwargs: "1000, 949")
    with pytest.raises(RuntimeError, match="headroom"):
        ensure_preload_capacity("0", 0.8)
    ensure_preload_capacity("0", 0.79)
