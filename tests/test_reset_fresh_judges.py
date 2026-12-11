from dataclasses import replace
from types import SimpleNamespace

import pytest

from seahaze.reset.api import APIResult
from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_judges import (
    build_fresh_judge_jobs,
    generate_fresh_judge_votes,
    require_fresh_judge_agreement,
)
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


def event(op=Operation.REVISE):
    return EventPlan(setting_id="s0", reset_type=ResetType.T3, operation=op, ambiguity=Ambiguity.L1,
                     setting_position=0.2, update_position=0.7, setting_text="Start with Hello.",
                     old_value="Hello", new_value="Welcome")


def result(text="Now use Welcome."):
    return {"s0": {"success": True, "source": "model", "text_private": text,
                   "thinking_disabled": True, "attempt_count": 1}}


class Fake(VLLMTextProvider):
    def __init__(self, name, text="Yes", *, status="stop", thinking=False):
        self.config = SimpleNamespace(model_path=name, chat_template_kwargs={"enable_thinking": thinking})
        self.completion = APIResult(text=text, input_tokens=10, output_tokens=2, provider_status=status)
        self.calls = []

    def generate(self, jobs, *, max_new_tokens, seed):
        self.calls.append((jobs, max_new_tokens, seed))
        return [self.completion for _ in jobs]


def test_blind_jobs_do_not_include_operation_or_new_value_as_metadata():
    jobs = build_fresh_judge_jobs([event()], result())
    assert len(jobs) == 1 and set(jobs[0]) == {"item_id", "messages"}
    # The candidate itself must be visible; gold-label metadata must not be.
    assert '"operation"' not in str(jobs[0]["messages"])
    assert '"new_value"' not in str(jobs[0]["messages"])


def test_two_distinct_local_judges_must_both_accept_changed_event():
    events = [event()]
    jobs = build_fresh_judge_jobs(events, result())
    qwen, gemma = Fake("qwen"), Fake("gemma", "yes.")
    left = generate_fresh_judge_votes(qwen, jobs, family="qwen", seed=1)
    right = generate_fresh_judge_votes(gemma, jobs, family="gemma", seed=2)
    assert require_fresh_judge_agreement(events, left, right) == {"s0": {"qwen_change": True, "gemma_change": True}}
    assert qwen.calls[0][1:] == (64, 1) and gemma.calls[0][1:] == (64, 2)


@pytest.mark.parametrize("text,status", [("No", "stop"), ("Yes, because", "stop"), ("Yes", "length")])
def test_disagreement_invalid_output_and_truncation_all_fail(text, status):
    events = [event()]
    jobs = build_fresh_judge_jobs(events, result())
    left = generate_fresh_judge_votes(Fake("qwen"), jobs, family="qwen", seed=1)
    right = generate_fresh_judge_votes(Fake("gemma", text, status=status), jobs, family="gemma", seed=2)
    with pytest.raises(ValueError, match="disagreement or rejection"):
        require_fresh_judge_agreement(events, left, right)


def test_mentions_require_two_no_votes():
    events = [event(Operation.MENTION)]
    jobs = build_fresh_judge_jobs(events, result("The earlier setting still applies."))
    qwen = generate_fresh_judge_votes(Fake("qwen", "No"), jobs, family="qwen", seed=1)
    gemma = generate_fresh_judge_votes(Fake("gemma", "No"), jobs, family="gemma", seed=2)
    assert require_fresh_judge_agreement(events, qwen, gemma)["s0"]["gemma_change"] is False


def test_empty_changes_need_no_calls_and_wrong_models_fail():
    events = [event(Operation.KEEP)]
    jobs = build_fresh_judge_jobs(events, {})
    qwen, gemma = Fake("qwen-gemma-shared"), Fake("qwen-gemma-shared")
    left = generate_fresh_judge_votes(qwen, jobs, family="qwen", seed=1)
    right = generate_fresh_judge_votes(gemma, jobs, family="gemma", seed=2)
    assert not qwen.calls and not gemma.calls
    with pytest.raises(ValueError, match="distinct"):
        require_fresh_judge_agreement(events, left, right)


def test_failed_or_duplicate_event_and_unconfigured_provider_fail():
    e = event()
    with pytest.raises(ValueError, match="coverage"):
        build_fresh_judge_jobs([e], {})
    with pytest.raises(ValueError, match="duplicate"):
        build_fresh_judge_jobs([e, replace(e)], result())
    jobs = build_fresh_judge_jobs([e], result())
    with pytest.raises(ValueError, match="thinking"):
        generate_fresh_judge_votes(Fake("qwen", thinking=True), jobs, family="qwen", seed=1)
    with pytest.raises(ValueError, match="model"):
        generate_fresh_judge_votes(Fake("gemma"), jobs, family="qwen", seed=1)
