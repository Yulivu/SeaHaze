from __future__ import annotations

from seahaze.reset.api import APIResult
from seahaze.reset.runner import VLLMTextProvider, expand_behavior_jobs, result_row


def test_expand_behavior_jobs_none_and_latest():
    item = {
        "item_id": "i1",
        "base_id": "b1",
        "messages": [{"role": "user", "content": "Hello"}],
        "reset_type": "T1",
        "operation": "keep",
    }
    jobs = expand_behavior_jobs([item])
    assert [job["condition"] for job in jobs] == ["none", "latest"]
    assert jobs[0]["messages"] == item["messages"]
    assert jobs[1]["messages"][0]["role"] == "system"


def test_result_row_classifies_empty():
    job = {"item_id": "i1"}
    row = result_row(job, APIResult("", 3, 0))
    assert row["status"] == "empty"
    assert row["response_text_private"] == ""


def test_first_token_choice_scores_uses_yes_no_classes():
    class Logprob:
        def __init__(self, value):
            self.logprob = value

    class Completion:
        token_ids = [1]
        logprobs = [{1: Logprob(-0.2), 2: Logprob(-1.5)}]

    class Output:
        outputs = [Completion()]

    class FakeLLM:
        def generate(self, prompts, params):
            assert prompts == ["prompt"]
            assert params == {
                "max_tokens": 1,
                "temperature": 0,
                "logprob_token_ids": [1, 2],
            }
            return [Output()]

    provider = object.__new__(VLLMTextProvider)
    provider.SamplingParams = lambda **kwargs: kwargs
    provider.llm = FakeLLM()
    provider.prompts = lambda jobs: ["prompt"]
    rows = provider.first_token_choice_scores(
        [{"item_id": "i1", "base_id": "b1", "operation": "revise"}],
        positive_ids={1},
        negative_ids={2},
    )
    assert rows[0]["label"] == "yes"
    assert rows[0]["score"] == 1.3
