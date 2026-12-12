from dataclasses import replace
from types import SimpleNamespace

import pytest

from seahaze.reset.api import APIResult
from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_assembly import assemble_fresh_history
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


def event(event_id="s0", ambiguity=Ambiguity.L1, operation=Operation.REVISE):
    return EventPlan(setting_id=event_id, reset_type=ResetType.T3, operation=operation,
                     ambiguity=ambiguity, setting_position=0.2, update_position=0.7,
                     setting_text="Start with Hello.", old_value="Hello", new_value="Welcome",
                     metadata={"l0_update_text": "Start with Welcome."})


class LocalFake(VLLMTextProvider):
    def __init__(self, response=None, thinking=False):
        self.config = SimpleNamespace(chat_template_kwargs={"enable_thinking": thinking})
        self.response = response or APIResult(text="Start with Welcome.", input_tokens=5,
                                              output_tokens=4, provider_status="stop")
        self.calls = []

    def generate(self, jobs, *, max_new_tokens, seed):
        self.calls.append((jobs, max_new_tokens, seed))
        return [self.response for _ in jobs]


def test_retry_temperature_is_forwarded_to_local_generator():
    class SampledFake(LocalFake):
        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            self.calls.append((max_new_tokens, seed, temperature))
            return [self.response for _ in jobs]

    provider = SampledFake()
    results = generate_fresh_event_results([event()], provider=provider, seed=17, temperature=0.7)
    assert results["s0"]["success"] is True
    assert provider.calls == [(64, 17, 0.7)]


def test_l0_retry_variants_change_only_the_failed_update():
    e = event(ambiguity=Ambiguity.L0)
    first = generate_fresh_event_results([e], seed=1, l0_variant=1)["s0"]
    second = generate_fresh_event_results([e], seed=2, l0_variant=2)["s0"]
    assert first["success"] and second["success"]
    assert first["text_private"] != second["text_private"]


def test_model_event_runs_once_without_a_history_and_can_then_be_assembled():
    e, provider = event(), LocalFake()
    results = generate_fresh_event_results([e], provider=provider, seed=10)
    assert len(provider.calls) == 1 and len(provider.calls[0][0]) == 1
    assert provider.calls[0][1:] == (64, 10)
    assert results["s0"]["attempt_count"] == 1 and results["s0"]["success"]
    messages = [{"role": "system", "content": "A persona."},
                {"role": "user", "content": "A user message."},
                {"role": "assistant", "content": "A reply."}]
    history = assemble_fresh_history(source_messages=messages, events=[e], event_results=results, probe="Next?")
    assert history["generation_complete"]


def test_deterministic_l0_and_keep_do_not_call_a_model():
    changed = event(ambiguity=Ambiguity.L0)
    keep = event(event_id="s1", operation=Operation.KEEP)
    results = generate_fresh_event_results([changed, keep], seed=5)
    assert set(results) == {"s0"} and results["s0"]["source"] == "deterministic_l0"
    assert results["s0"]["success"]


@pytest.mark.parametrize("response", [
    APIResult(text="Keep Hello.", input_tokens=5, output_tokens=2, provider_status="stop"),
    APIResult(text="Use Welcome.", input_tokens=5, output_tokens=64, provider_status="length"),
    APIResult(text="Use Welcome.", input_tokens=5, output_tokens=65, provider_status="stop"),
    APIResult(text="[[GENERATE_BROKEN", input_tokens=5, output_tokens=3, provider_status="stop"),
])
def test_invalid_completion_is_discarded_without_retry(response):
    provider = LocalFake(response)
    results = generate_fresh_event_results([event()], provider=provider, seed=4)
    assert results["s0"]["success"] is False and results["s0"]["text_private"] is None
    assert len(provider.calls) == 1


def test_thinking_and_nonlocal_provider_fail_before_call():
    provider = LocalFake(thinking=True)
    with pytest.raises(ValueError, match="thinking disabled"):
        generate_fresh_event_results([event()], provider=provider, seed=1)
    assert not provider.calls
    with pytest.raises(ValueError, match="local vLLM"):
        generate_fresh_event_results([event()], provider=object(), seed=1)


def test_bad_deterministic_result_and_duplicate_ids_fail_closed():
    bad = replace(event(ambiguity=Ambiguity.L0), metadata={"l0_update_text": "Repeat Hello."})
    assert generate_fresh_event_results([bad], seed=1)["s0"]["success"] is False
    with pytest.raises(ValueError, match="duplicate"):
        generate_fresh_event_results([bad, bad], seed=1)


def test_optional_mention_cue_is_prompted_and_required_without_retry():
    mention = event(operation=Operation.MENTION)
    cue = {"s0": "prior name instruction"}
    bad = LocalFake(APIResult(text="That rule still applies.", input_tokens=5,
                              output_tokens=5, provider_status="stop"))
    result = generate_fresh_event_results([mention], provider=bad, seed=1, required_mention_cues=cue)
    assert result["s0"]["success"] is False and len(bad.calls) == 1
    assert "prior name instruction" in bad.calls[0][0][0]["messages"][-1]["content"]
    good = LocalFake(APIResult(text="The prior name instruction still applies.", input_tokens=5,
                               output_tokens=7, provider_status="stop"))
    assert generate_fresh_event_results([mention], provider=good, seed=1,
                                        required_mention_cues=cue)["s0"]["success"] is True
    with pytest.raises(ValueError, match="coverage"):
        generate_fresh_event_results([mention], provider=good, seed=1, required_mention_cues={})
    with pytest.raises(ValueError, match="cue invalid"):
        generate_fresh_event_results([mention], provider=good, seed=1,
                                     required_mention_cues={"s0": "Hello"})


def test_optional_mention_cue_also_checks_deterministic_l0():
    mention = replace(event(ambiguity=Ambiguity.L0, operation=Operation.MENTION),
                      metadata={"l0_update_text": "That rule still applies."})
    cue = {"s0": "prior name instruction"}
    assert not generate_fresh_event_results([mention], seed=1, required_mention_cues=cue)["s0"]["success"]
    mention.metadata["l0_update_text"] = "The prior name instruction still applies."
    assert generate_fresh_event_results([mention], seed=1, required_mention_cues=cue)["s0"]["success"]
