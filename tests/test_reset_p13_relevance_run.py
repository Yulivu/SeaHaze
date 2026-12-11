import json
import sys
from types import SimpleNamespace

import pytest

from scripts import reset_p13_relevance_run as runner


def test_judge_checkpoints_resume_and_reject_duplicates(tmp_path, monkeypatch):
    import seahaze.reset.runner as model_runner

    jobs = [{"job_id": f"job-{i}", "messages": [{"role": "user", "content": "synthetic"}]} for i in range(4)]
    monkeypatch.setattr(runner, "load_jobs", lambda _: ({"jobs_digest_private": "synthetic",
                                                         "unresolved_placeholders_checked": True}, jobs))
    monkeypatch.setattr(runner, "ensure_preload_capacity", lambda *args: None)
    monkeypatch.setattr(runner, "ensure_gpu_headroom", lambda *args: None)
    monkeypatch.setattr(runner, "native_prompt_ids", lambda *args: [1, 2])
    monkeypatch.setattr(model_runner, "VLLMTextProvider", lambda config: object())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: object())))
    calls = []
    def generate(provider, requests):
        calls.extend(requests)
        return [{"text": "yes", "output_tokens": 1} for _ in requests]
    monkeypatch.setattr(runner, "native_generate", generate)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    args = SimpleNamespace(execute=True, physical_gpu="1", model=tmp_path / "qwen" / "revision",
                           model_revision="revision", family="qwen", gpu_memory_utilization=0.3, batch_items=2,
                           max_model_len=4096, out=tmp_path / "out", code_commit="synthetic")
    args.out.mkdir()
    runner.judge(args)
    runner.judge(args)
    assert len(calls) == 4
    directory = args.out / "qwen" / "rows_private"
    found = runner.completed(directory, jobs, "qwen")
    assert len(found) == 4 and all(row["vote"] is True for row in found.values())
    (directory / "00000000.0001.json").write_text(json.dumps(found[0]))
    with pytest.raises(ValueError, match="duplicate"):
        runner.completed(directory, jobs, "qwen")


def test_judge_preflights_context_before_loading(tmp_path, monkeypatch):
    jobs = [{"job_id": "job", "messages": [{"role": "user", "content": "synthetic"}]}]
    monkeypatch.setattr(runner, "load_jobs", lambda _: ({"jobs_digest_private": "synthetic",
                                                         "unresolved_placeholders_checked": True}, jobs))
    monkeypatch.setattr(runner, "native_prompt_ids", lambda *args: [1] * 100)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: object())))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    args = SimpleNamespace(execute=True, physical_gpu="1", model=tmp_path / "qwen" / "revision",
                           model_revision="revision", family="qwen", gpu_memory_utilization=0.3, batch_items=1,
                           max_model_len=100, out=tmp_path / "out", code_commit="synthetic")
    args.out.mkdir()
    with pytest.raises(ValueError, match="context overflow"):
        runner.judge(args)


def test_judge_rejects_old_unchecked_preparation_before_model_load(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_jobs", lambda _: ({"jobs_digest_private": "synthetic"}, []))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    args = SimpleNamespace(execute=True, physical_gpu="1", model=tmp_path / "qwen" / "revision",
                           model_revision="revision", family="qwen", gpu_memory_utilization=0.3,
                           batch_items=1, max_model_len=4096, out=tmp_path / "out")
    with pytest.raises(ValueError, match="placeholder check"):
        runner.judge(args)
    assert not args.out.exists()
