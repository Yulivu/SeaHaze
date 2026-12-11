import argparse
import json

import pytest

from scripts import reset_p12_conditional as runner


def checkpoint(root, family, index, item_id, vote):
    directory = root / family / "rows_private"
    directory.mkdir(parents=True, exist_ok=True)
    row = {"item_id": item_id, "family": family, "response_private": str(vote), "vote": vote, "output_tokens": 1}
    (directory / f"{index:06d}.0000.json").write_text(json.dumps(row), encoding="utf-8")


def test_third_model_receives_only_first_two_split_cases(tmp_path, monkeypatch):
    import seahaze.reset.runner as model_runner

    source, out = tmp_path / "source", tmp_path / "run"
    jobs = [{"item_id": name, "operation": "revoke", "target": 1, "r_count": 1,
             "messages": [{"role": "user", "content": "synthetic"}]} for name in ("a", "b", "c")]
    for family in runner.FIRST:
        checkpoint(source, family, 0, "a", 1)
    checkpoint(out, "qwen", 1, "b", 1)
    checkpoint(out, "gemma", 1, "b", 0)
    checkpoint(out, "qwen", 2, "c", 0)
    checkpoint(out, "gemma", 2, "c", 0)
    manifest = {"selfcheck_ids_private": ["a"]}
    monkeypatch.setattr(runner, "load", lambda args: ({"jobs_digest_private": "synthetic"}, source, manifest, jobs))
    monkeypatch.setattr(runner, "ensure_preload_capacity", lambda *args: None)
    monkeypatch.setattr(runner, "ensure_gpu_headroom", lambda *args: None)
    monkeypatch.setattr(model_runner, "VLLMTextProvider", lambda config: object())
    requested = []
    def generate(provider, requests):
        requested.extend(request["item_id"] for request in requests)
        return [{"text": "1", "output_tokens": 1} for _ in requests]
    monkeypatch.setattr(runner, "native_generate", generate)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    passed = tmp_path / "selfcheck.json"
    passed.write_text(json.dumps({"selfcheck": {"judges": {family: {"judged": 100, "correct": 95}
                                                              for family in ("qwen", "gemma", "llama")}}}))
    args = argparse.Namespace(execute=True, physical_gpu="0", family="llama", model=tmp_path / "llama",
                              model_revision="llama", gpu_memory_utilization=0.3, batch_items=2,
                              max_model_len=4096, out=out, code_commit="synthetic", selfcheck_report=passed)
    runner.judge(args)
    assert requested == ["b"]
    found = runner.completed(out / "llama" / "rows_private", jobs, "llama")
    assert set(found) == {1}
    runner.judge(args)
    assert requested == ["b"]


def test_conditional_full_run_rejects_failed_selfcheck_before_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    report = tmp_path / "selfcheck.json"
    report.write_text(json.dumps({"selfcheck": {"judges": {family: {"judged": 100, "correct": 17}
                                                              for family in ("qwen", "gemma", "llama")}}}))
    args = argparse.Namespace(execute=True, physical_gpu="0", family="llama", model=tmp_path / "llama",
                              model_revision="llama", gpu_memory_utilization=0.3, batch_items=2,
                              selfcheck_report=report)
    with pytest.raises(ValueError, match="self-check gate"):
        runner.judge(args)
