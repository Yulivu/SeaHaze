import json
import sys
from types import SimpleNamespace

import pytest

from scripts import reset_p11_d_run as runner
from tests.test_reset_p11_d_audit import record


def test_prepare_keeps_shortfall_and_never_exposes_program_score(tmp_path):
    sample = record("T1", "revise", 0)
    sample["item"]["setting"].update(operation="revise", check_kind="phrase")
    sample["program_score_private"] = True
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(sample) + "\n")
    out = tmp_path / "out"
    runner.prepare(SimpleNamespace(records=source, out=out, code_commit="test"))
    manifest, jobs = runner.load(out)
    assert manifest["summary"]["complete"] is False
    assert len(manifest["summary"]["shortfalls"]) == 27
    assert "program_score_private" not in str(jobs)


def test_prepare_rejects_unresolved_nonfocus_history(tmp_path):
    sample = record("T1", "revise", 0)
    sample["item"]["setting"].update(operation="revise", check_kind="phrase")
    sample["item"]["messages"][1]["content"] = "[[GENERATE_L1_UPDATE_0]]"
    sample["program_score_private"] = True
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(sample) + "\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="placeholder"):
        runner.prepare(SimpleNamespace(records=source, out=out, code_commit="test"))
    assert not out.exists()


def test_judge_stops_before_loading_model_if_coverage_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load", lambda _: ({"summary": {"complete": False}}, []))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    args = SimpleNamespace(execute=True, physical_gpu="1", family="qwen", model=tmp_path / "qwen",
                           model_revision="qwen", batch_items=2, max_model_len=4096,
                           gpu_memory_utilization=0.3, out=tmp_path)
    with pytest.raises(ValueError, match="coverage"):
        runner.judge(args)


def test_judge_resumes_existing_checkpoints(tmp_path, monkeypatch):
    import seahaze.reset.runner as model_runner

    jobs = [{"job_id": f"job-{i}", "messages": [{"role": "user", "content": "synthetic"}]} for i in range(3)]
    monkeypatch.setattr(runner, "load", lambda _: ({"summary": {"complete": True},
                                                    "jobs_digest_private": "synthetic",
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
    args = SimpleNamespace(execute=True, physical_gpu="1", family="qwen", model=tmp_path / "qwen",
                           model_revision="qwen", batch_items=2, max_model_len=4096,
                           gpu_memory_utilization=0.3, out=tmp_path, code_commit="test")
    runner.judge(args)
    runner.judge(args)
    assert len(calls) == 3


def test_judge_rejects_unchecked_legacy_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load", lambda _: ({"summary": {"complete": True}}, []))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    args = SimpleNamespace(execute=True, physical_gpu="1", family="qwen", model=tmp_path / "qwen",
                           model_revision="qwen", batch_items=1, max_model_len=4096,
                           gpu_memory_utilization=0.3, out=tmp_path / "output")
    with pytest.raises(ValueError, match="placeholder check"):
        runner.judge(args)
    assert not args.out.exists()
