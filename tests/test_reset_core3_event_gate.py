import copy

import pytest

from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_event_gate import event_verdict, revoke_wording_allowed
from seahaze.reset.core3_no_replacement import bind_bundle, build_jobs
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.fresh_judges import build_fresh_judge_jobs
from seahaze.reset.types import Ambiguity, Operation, ResetType


def fixture():
    event = EventPlan(setting_id="event", reset_type=ResetType.T2, operation=Operation.REVOKE,
                      ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                      setting_text="Call me Jordan.", old_value="Jordan", new_value=None,
                      metadata={"l0_update_text": "Stop using that name."})
    results = generate_fresh_event_results([event], seed=1)
    changes, replacements = build_fresh_judge_jobs([event], results), build_jobs([event], results)
    models = {family: f"models/{family}" for family in ("qwen", "gemma")}
    def bundle(jobs, family, vote):
        return bind_bundle(jobs, {"family": family, "model_path_private": models[family],
                                  "thinking_disabled": True, "votes_private": {"event": vote}})
    votes = {f"{family}_{kind}": bundle(jobs, family, vote)
             for family in models for kind, jobs, vote in (("change", changes, True), ("replacement", replacements, False))}
    return event, results["event"], models, votes


def test_conservative_revoke_lexical_screen():
    event, result, _, _ = fixture()
    assert revoke_wording_allowed(event, result)
    for text in ("Use a different name instead.", "Switch to Quinn.", "Update it to Quinn.", "Say Quinn."):
        assert not revoke_wording_allowed(event, {"text_private": text})


def test_two_separate_judgments_reject_only_this_event_and_provenance_is_fatal():
    event, result, models, votes = fixture()
    assert event_verdict(event, result, models=models, **votes) == "accepted"
    bad = copy.deepcopy(votes)
    bad["gemma_change"]["votes_private"]["event"] = False
    assert event_verdict(event, result, models=models, **bad) == "ordinary_judge_rejected"
    bad = copy.deepcopy(votes)
    bad["qwen_replacement"]["votes_private"]["event"] = True
    assert event_verdict(event, result, models=models, **bad) == "replacement_judge_rejected"
    bad = copy.deepcopy(votes)
    bad["qwen_change"]["jobs_sha256"] = "wrong"
    with pytest.raises(ValueError, match="provenance"):
        event_verdict(event, result, models=models, **bad)
