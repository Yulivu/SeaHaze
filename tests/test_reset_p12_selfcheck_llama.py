import sys
from types import SimpleNamespace

from scripts import reset_p12_selfcheck_llama as runner


def test_full_sample_is_checkpointed_and_resumed(tmp_path, monkeypatch):
    import seahaze.reset.runner as model_runner

    jobs = [{"item_id": f"item-{i}", "operation": "revoke", "target": 1, "r_count": 2,
             "messages": [{"role": "user", "content": "synthetic"}]} for i in range(100)]
    previous = {i: {"item_id": jobs[i]["item_id"], "family": "llama", "response_private": "1",
                    "output_tokens": 1, "vote": 1} for i in range(15)}
    monkeypatch.setattr(runner, "sample_jobs", lambda *args: ({"jobs_digest_private": "synthetic"}, jobs, previous))
    monkeypatch.setattr(runner, "digest", lambda _: "synthetic")
    monkeypatch.setattr(runner, "ensure_preload_capacity", lambda *args: None)
    monkeypatch.setattr(runner, "ensure_gpu_headroom", lambda *args: None)
    monkeypatch.setattr(runner, "native_prompt_ids", lambda *args: [1, 2])
    monkeypatch.setattr(model_runner, "VLLMTextProvider", lambda config: object())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: object())))
    calls = []
    def generate(provider, requests):
        calls.extend(requests)
        return [{"text": "1", "output_tokens": 1} for _ in requests]
    monkeypatch.setattr(runner, "native_generate", generate)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    args = SimpleNamespace(execute=True, physical_gpu="1", model=tmp_path / "llama" / "revision",
                           model_revision="revision", gpu_memory_utilization=0.3, batch_items=7,
                           max_model_len=4096, source=tmp_path / "source", conditional=tmp_path / "previous",
                           out=tmp_path / "out", code_commit="synthetic")
    runner.run(args)
    assert len(calls) == 85
    rows = previous | runner.completed(args.out / "rows_private", jobs, "llama")
    assert runner.counts(jobs, rows) == {"judged": 100, "correct": 100, "zero": 0,
                                       "wrong_number": 0, "invalid": 0}
    runner.run(args)
    assert len(calls) == 85
