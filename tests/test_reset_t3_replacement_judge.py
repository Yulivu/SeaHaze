import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import reset_t3_replacement_judge as runner
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.t3_replacement import prepare_replacements, resolve_replacements
from tests.test_reset_t3_replacement import source


def test_judge_jobs_replay_resolved_and_do_not_leak_label(tmp_path, monkeypatch):
    v1 = [source("a", "L1")]
    v2, _ = build_dev_v2(v1)
    candidates, updates = prepare_replacements(v1, v2, {"T3": ["new opening"]}, expected=1)
    generated = {updates[0]["item_id"]: "Start with new opening."}
    resolved = resolve_replacements(candidates, generated)
    prepared, generation = tmp_path / "prepared", tmp_path / "generation"
    prepared.mkdir()
    generation.mkdir()
    raw = b'{}'
    (prepared / "manifest_private.json").write_bytes(raw)
    manifest = {"stage": "t3_update_generation", "prepared_digest_private": hashlib.sha256(raw).hexdigest(),
                "template_input": "native_token_ids", "thinking": False, "temperature": 0,
                "max_new_tokens": 64, "jobs": 1}
    (generation / "manifest_private.json").write_text(json.dumps(manifest))
    (generation / "resolved_private.json").write_text(json.dumps({"items": resolved}))
    monkeypatch.setattr(runner, "verify_preparation", lambda *args: (candidates, updates))
    monkeypatch.setattr(runner, "checkpoints", lambda *args: {(0, 0): {
        "failure_reason": None, "text_private": generated[updates[0]["item_id"]]}})
    _, jobs = runner.judge_jobs(prepared, generation, None, None, None)
    prompt = str(jobs[0]["messages"])
    assert '"operation"' not in prompt and '"new_value"' not in prompt
    assert "old opening" in prompt and "new opening" in prompt
    (generation / "resolved_private.json").write_text('{}')
    with pytest.raises(ValueError, match="differs"):
        runner.judge_jobs(prepared, generation, None, None, None)


def test_native_judge_uses_token_ids_and_fails_on_missing_class(monkeypatch):
    monkeypatch.setattr(runner, "native_prompt_ids", lambda *args: [10, 11])
    calls = []
    class LLM:
        def generate(self, prompts, params, *, use_tqdm):
            calls.append((prompts, params, use_tqdm))
            completion = SimpleNamespace(token_ids=[1], logprobs=[{1: -0.5, 2: -1.5}])
            return [SimpleNamespace(outputs=[completion])]
    provider = SimpleNamespace(tokenizer=object(), llm=LLM(), SamplingParams=lambda **kwargs: kwargs)
    judge = runner.NativeJudge(provider, 64)
    rows = judge.first_token_choice_scores([{"item_id": "a", "messages": []}], positive_ids={1}, negative_ids={2})
    assert rows == [{"item_id": "a", "score": 1.0}]
    assert calls[0][0] == [{"prompt_token_ids": [10, 11]}]
    with pytest.raises(ValueError, match="classes missing"):
        judge.first_token_choice_scores([{"item_id": "a", "messages": []}], positive_ids={1}, negative_ids={3})
