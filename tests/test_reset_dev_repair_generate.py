import json
from types import SimpleNamespace

import pytest

from scripts import reset_dev_repair_generate as runner


def requests(n):
    return [{"request_id": f"repair-{i}", "key_private": ["history", str(i)],
             "item_private": {"setting": {"reset_type": "T2", "operation": "revise", "ambiguity": "L1",
                                           "old_value": "old", "new_value": "new"}}} for i in range(n)]


def provider():
    return SimpleNamespace(tokenizer=object(), config=SimpleNamespace(max_model_len=4096))


def test_shard_checkpoint_resume_and_failed_partial_preserved(tmp_path, monkeypatch):
    jobs = requests(3)
    monkeypatch.setattr(runner, "native_prompt_ids", lambda *args: [1, 2])
    calls = []

    def interrupted(_provider, batch):
        calls.append(len(batch))
        if len(calls) == 2:
            raise RuntimeError("synthetic interruption")
        return [{"text": "new", "output_tokens": 1} for _ in batch]

    monkeypatch.setattr(runner, "native_generate", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        runner.fill(jobs, provider(), tmp_path, batch_items=2, check_gpu=lambda: None)
    assert len(runner.load_attempts(tmp_path, jobs)) == 2
    broken = tmp_path / "000002.0000.0000.json"
    broken.write_text("{", encoding="utf-8")
    monkeypatch.setattr(runner, "native_generate", lambda _provider, batch:
                        [{"text": "new", "output_tokens": 1} for _ in batch])
    assert runner.fill(jobs, provider(), tmp_path, batch_items=2, check_gpu=lambda: None) == 3
    assert broken.read_text(encoding="utf-8") == "{"
    assert len(runner.load_attempts(tmp_path, jobs)) == 3
    assert (tmp_path / "000002.0000.0001.json").exists()


def test_three_identical_failures_stop_and_do_not_repeat(tmp_path, monkeypatch):
    jobs = requests(2)
    monkeypatch.setattr(runner, "native_prompt_ids", lambda *args: [1, 2])
    batches = []

    def generate(_provider, batch):
        batches.append(len(batch))
        return [{"text": "missing", "output_tokens": 1} for _ in batch]

    monkeypatch.setattr(runner, "native_generate", generate)
    with pytest.raises(RuntimeError, match="three identical"):
        runner.fill(jobs, provider(), tmp_path, batch_items=1, check_gpu=lambda: None)
    assert len(batches) == 5
    with pytest.raises(RuntimeError, match="three identical"):
        runner.fill(jobs, provider(), tmp_path, batch_items=1, check_gpu=lambda: None)
    assert len(batches) == 5


def test_checkpoint_validation_and_marker_fail_closed(tmp_path):
    job = requests(1)[0]
    assert runner.failure(job["item_private"], "new [[GENERATE_BAD") == "placeholder"
    row = {"request_id": job["request_id"], "attempt": 0, "text_private": "new", "output_tokens": 1,
           "failure_reason": None}
    runner.save_attempt(tmp_path, 0, 0, row)
    assert len(runner.load_attempts(tmp_path, [job])) == 1
    row["failure_reason"] = "new_missing"
    (tmp_path / "000000.0000.0000.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="validation mismatch"):
        runner.load_attempts(tmp_path, [job])
