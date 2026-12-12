from dataclasses import replace

import pytest

from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_no_replacement import bind_bundle, build_jobs, collect
from seahaze.reset.types import Ambiguity, Operation, ResetType


def fixture():
    event = EventPlan(setting_id="s1", reset_type=ResetType.T2, operation=Operation.REVOKE,
                      ambiguity=Ambiguity.L0, setting_position=0.1, update_position=0.6,
                      setting_text="Call me Jordan.", old_value="Jordan", new_value=None)
    results = {"s1": {"success": True, "source": "deterministic_l0",
                      "text_private": "Please stop using that name."}}
    jobs = build_jobs([event], results)
    def bundle(family, vote):
        return bind_bundle(jobs, {"family": family, "model_path_private": f"models/{family}",
                                  "thinking_disabled": True, "votes_private": {"s1": vote}})
    return event, results, jobs, bundle("qwen", False), bundle("gemma", False)


def test_no_replacement_judgment_is_separate_and_blind():
    event, results, jobs, qwen, gemma = fixture()
    assert "revoke" not in str(jobs).lower()
    assert collect([event], results, qwen, gemma) == {"s1": {"qwen": True, "gemma": True}}
    gemma["votes_private"]["s1"] = None
    assert not collect([event], results, qwen, gemma)["s1"]["gemma"]
    gemma["votes_private"]["s1"] = True
    assert not collect([event], results, qwen, gemma)["s1"]["gemma"]


def test_changed_text_wrong_family_and_missing_vote_fail_closed():
    event, results, jobs, qwen, gemma = fixture()
    changed = {"s1": {**results["s1"], "text_private": "Stop using that name now."}}
    with pytest.raises(ValueError, match="jobs mismatch"):
        collect([event], changed, qwen, gemma)
    with pytest.raises(ValueError, match="new value"):
        build_jobs([replace(event, new_value="Other")], results)
    gemma["model_path_private"] = "models/qwen"
    with pytest.raises(ValueError, match="provenance"):
        collect([event], results, qwen, gemma)
    with pytest.raises(ValueError, match="coverage"):
        bind_bundle(jobs, {"votes_private": {}})
    with pytest.raises(ValueError, match="duplicate"):
        build_jobs([event, event], results)
