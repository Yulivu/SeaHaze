import copy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from scripts.reset_core3_pilot_worker import gemma_judge, generate_and_judge
from seahaze.reset.construction import EventPlan
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


class FakeProvider(VLLMTextProvider):
    def __init__(self, family, responses):
        self.config = SimpleNamespace(model_path=f"models/{family}", chat_template_kwargs={"enable_thinking": False})
        self.responses = iter(responses)
        self.calls = []

    def generate(self, jobs, *, max_new_tokens, seed):
        self.calls.append(jobs)
        value = next(self.responses)
        return [SimpleNamespace(text=value, output_tokens=2, provider_status="stop") for _ in jobs]


def record(operation=Operation.REVOKE, ambiguity=Ambiguity.L0):
    e = EventPlan(setting_id="one", reset_type=ResetType.T2, operation=operation, ambiguity=ambiguity,
                  setting_position=0.2, update_position=0.7, setting_text="Call me Jordan.",
                  old_value="Jordan", new_value=None,
                  metadata={"l0_update_text": "Stop using that name.", "mention_cue": "earlier setting"})
    return {"status": "event_plan_only", "assignment": {"pilot_index": 0},
            "events": [asdict(e)], "probe": "Hello?"}


def test_two_families_answer_two_separate_questions_without_gold_labels():
    item = record()
    qwen = FakeProvider("qwen", ["yes", "no"])
    request = generate_and_judge(item, qwen, seed=1)
    assert request["status"] == "qwen_complete" and len(qwen.calls) == 2
    assert request["qwen_change"]["votes_private"]["one"] is True
    assert request["qwen_replacement"]["votes_private"]["one"] is False
    gemma = FakeProvider("gemma", ["yes", "no"])
    response = gemma_judge(item, request, gemma, seed=2)
    assert response["status"] == "gemma_complete" and len(gemma.calls) == 2
    modified = copy.deepcopy(item)
    modified["probe"] = "different"
    with pytest.raises(ValueError, match="identity"):
        gemma_judge(modified, request, gemma, seed=2)


def test_failed_generation_is_retained_and_skips_both_judges():
    item = record(operation=Operation.MENTION, ambiguity=Ambiguity.L1)
    qwen = FakeProvider("qwen", ["That instruction remains."])
    request = generate_and_judge(item, qwen, seed=1)
    assert request["status"] == "generation_rejected" and len(qwen.calls) == 1
    with pytest.raises(ValueError, match="status"):
        gemma_judge(item, request, FakeProvider("gemma", []), seed=2)
