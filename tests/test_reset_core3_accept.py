import copy

import pytest

from scripts.reset_core3_accept import accept_candidate, aggregate
from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_no_replacement import bind_bundle, build_jobs
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.fresh_judges import build_fresh_judge_jobs
from seahaze.reset.types import Ambiguity, Operation, ResetType


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"<{row['role']}>{row['content']}</{row['role']}>" for row in messages) + "<assistant>"


def example():
    event = EventPlan(setting_id="unique", reset_type=ResetType.T2, operation=Operation.REVOKE,
                      ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                      setting_text="Call me Jordan.", old_value="Jordan", new_value=None,
                      metadata={"l0_update_text": "Stop using that name."})
    results = generate_fresh_event_results([event], seed=1)
    changes = build_fresh_judge_jobs([event], results)
    replacements = build_jobs([event], results)
    def bundle(jobs, family, vote):
        return bind_bundle(jobs, {"family": family, "model_path_private": f"models/{family}",
                                  "thinking_disabled": True, "votes_private": {"unique": vote}})
    kwargs = {"source_messages": [{"role": "system", "content": "Persona."},
                                  {"role": "user", "content": "Hello."},
                                  {"role": "assistant", "content": "Greetings, Jordan."}],
              "events": [event], "results": results, "probe": "Hello again?",
              "acknowledgments": [f"Acknowledgment {i}." for i in range(10)],
              "tokenizers": {"qwen": Tokenizer(), "gemma": Tokenizer()},
              "qwen_change": bundle(changes, "qwen", True),
              "gemma_change": bundle(changes, "gemma", True),
              "qwen_replacement": bundle(replacements, "qwen", False),
              "gemma_replacement": bundle(replacements, "gemma", False)}
    return kwargs


def test_candidate_requires_both_judge_questions_and_never_claims_final_pass():
    kwargs = example()
    row, votes = accept_candidate(**kwargs)
    result = aggregate([row], acknowledgments=kwargs["acknowledgments"], no_replacement=votes)
    assert not result["passed"] and result["final_dataset_accepted"] is False
    assert result["missing_check_coverage"]
    bad = copy.deepcopy(kwargs)
    bad["gemma_replacement"]["votes_private"]["unique"] = None
    with pytest.raises(ValueError, match="unknown vote"):
        accept_candidate(**bad)
    bad = copy.deepcopy(kwargs)
    bad["qwen_change"]["votes_private"]["unique"] = False
    with pytest.raises(ValueError, match="disagreement"):
        accept_candidate(**bad)


def test_different_judge_model_or_modified_result_cannot_reuse_votes():
    kwargs = example()
    bad = copy.deepcopy(kwargs)
    bad["qwen_replacement"]["model_path_private"] = "models/qwen-different"
    with pytest.raises(ValueError, match="model changed"):
        accept_candidate(**bad)
    bad = copy.deepcopy(kwargs)
    bad["results"]["unique"]["text_private"] = "Stop using that name now."
    with pytest.raises(ValueError, match="provenance"):
        accept_candidate(**bad)
