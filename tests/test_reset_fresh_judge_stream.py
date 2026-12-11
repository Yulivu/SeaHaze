import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_fresh_judge_stream import judge_batch, read_ready_batch
from seahaze.reset.api import APIResult
from seahaze.reset.construction import EventPlan
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


class Fake(VLLMTextProvider):
    def __init__(self, out):
        self.config = SimpleNamespace(model_path="gemma-model", chat_template_kwargs={"enable_thinking": False})
        self.out, self.calls = out, 0

    def generate(self, jobs, *, max_new_tokens, seed):
        assert (self.out / "batch_000_intent_private.json").exists()
        self.calls += 1
        return [APIResult(text="Yes", input_tokens=1, output_tokens=1, provider_status="stop") for _ in jobs]


def files(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    event = EventPlan(setting_id="s0", reset_type=ResetType.T3, operation=Operation.REVISE,
                      ambiguity=Ambiguity.L1, setting_position=0.2, update_position=0.7,
                      setting_text="Start with Hello.", old_value="Hello", new_value="Welcome")
    private_write(source / "batch_000_intent_private.json", {"candidates": [{"events": [asdict(event)]}]})
    result = {"s0": {"success": True, "source": "model", "text_private": "Now start with Welcome.",
                     "thinking_disabled": True, "attempt_count": 1}}
    return source, out, result


def test_stream_waits_for_complete_output_and_journals_votes(tmp_path):
    source, out, result = files(tmp_path)
    assert read_ready_batch(source, 0) is None
    path = source / "batch_000_results_private.json"
    path.write_text('{"event_results":')
    assert read_ready_batch(source, 0) is None
    path.write_text(json.dumps({"event_results": result}) + "\n")
    fake = Fake(out)
    assert judge_batch(source, out, 0, fake, "gemma") == {"judge_jobs": 1, "generation_rejected": 0}
    assert fake.calls == 1
    votes = json.loads((out / "batch_000_votes_private.json").read_text())
    assert votes["votes_private"] == {"s0": True}
    with pytest.raises(FileExistsError):
        judge_batch(source, out, 0, fake, "gemma")
    assert fake.calls == 1


def test_failed_generation_is_discarded_not_judged(tmp_path):
    source, out, result = files(tmp_path)
    result["s0"]["success"] = False
    private_write(source / "batch_000_results_private.json", {"event_results": result})
    fake = Fake(out)
    assert judge_batch(source, out, 0, fake, "gemma") == {"judge_jobs": 0, "generation_rejected": 1}
    assert fake.calls == 0


def test_missing_or_extra_results_are_rejected(tmp_path):
    source, _, result = files(tmp_path)
    result["unexpected"] = result["s0"]
    private_write(source / "batch_000_results_private.json", {"event_results": result})
    with pytest.raises(ValueError, match="identities"):
        read_ready_batch(source, 0)
