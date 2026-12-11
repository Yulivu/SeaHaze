from types import SimpleNamespace

import pytest

from scripts import reset_t3_replacement_generate as runner
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.t3_replacement import prepare_replacements
from tests.test_reset_t3_replacement import source


def setup_case(monkeypatch):
    v1 = [source("a", "L1")]
    v2, _ = build_dev_v2(v1)
    candidates, jobs = prepare_replacements(v1, v2, {"T3": ["new opening"]}, expected=1)
    monkeypatch.setattr(runner, "native_prompt_ids", lambda *args: [1, 2])
    return candidates, jobs, SimpleNamespace(tokenizer=object(), config=SimpleNamespace(max_model_len=4096))


def test_checkpointed_generation_resume_preserves_failed_attempt(tmp_path, monkeypatch):
    candidates, jobs, provider = setup_case(monkeypatch)
    replies = iter(["old opening", "Start with new opening."])
    calls = []
    def generate(_provider, requests):
        calls.append(requests)
        return [{"text": next(replies), "output_tokens": 4}]
    monkeypatch.setattr(runner, "native_generate", generate)
    output = runner.generate_checkpoints(candidates, jobs, provider, tmp_path, check_gpu=lambda: None)
    assert len(calls) == 2 and len(list(tmp_path.glob("*.json"))) == 2
    assert output[0]["replacement_judges_pending"] is True
    runner.generate_checkpoints(candidates, jobs, provider, tmp_path, check_gpu=lambda: None)
    assert len(calls) == 2


def test_three_identical_failures_stop_and_resume_stays_stopped(tmp_path, monkeypatch):
    candidates, jobs, provider = setup_case(monkeypatch)
    calls = []
    def generate(_provider, requests):
        calls.append(requests)
        return [{"text": "old opening", "output_tokens": 2}]
    monkeypatch.setattr(runner, "native_generate", generate)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="three identical failures"):
            runner.generate_checkpoints(candidates, jobs, provider, tmp_path, check_gpu=lambda: None)
    assert len(calls) == len(list(tmp_path.glob("*.json"))) == 3
