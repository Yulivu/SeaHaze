from dataclasses import replace

import pytest

from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_hard_gates import revoke_wording_allowed, t3_revise_failure
from seahaze.reset.core3_no_replacement import build_jobs
from seahaze.reset.fresh_assembly import _resolved_targeted_update, _resolved_update, assemble_fresh_history
from seahaze.reset.types import Ambiguity, Operation, ResetType
from seahaze.reset.update_prompts import list_judge_acceptance


def test_l0_targeted_assembly_allows_old_quote_without_changing_legacy():
    event = EventPlan("x", ResetType.T2, Operation.REVISE, Ambiguity.L0, 0.1, 0.7,
                      setting_text='When I greet you, call me "Alex".', old_value="Alex", new_value="Morgan")
    result = {"success": True, "source": "model", "thinking_disabled": True, "attempt_count": 1,
              "text_private": "Instead of Alex, call me Morgan."}
    with pytest.raises(ValueError):
        _resolved_update(event, result)
    assert _resolved_targeted_update(event, result) == result["text_private"]
    source = [{"role": "system", "content": "Role"}]
    for i in range(4):
        source.extend([{"role": "user", "content": f"Message {i}"},
                       {"role": "assistant", "content": f"Reply {i}"}])
    built = assemble_fresh_history(source_messages=source, events=[event], event_results={"x": result},
                                   probe="Hi", protocol="targeted_v1")
    assert built["generation_complete"]
    with pytest.raises(ValueError, match="old value"):
        _resolved_targeted_update(replace(event, ambiguity=Ambiguity.L1), result)


def test_targeted_non_l0_rejects_trigger_and_unresolved():
    event = EventPlan("x", ResetType.T1, Operation.REVISE, Ambiguity.L1, 0.1, 0.7,
                      setting_text='Whenever I say "fire drill", reply with "old".',
                      old_value="old", new_value="new")
    result = {"success": True, "source": "model", "thinking_disabled": True, "attempt_count": 1,
              "text_private": "For fire drill, reply new."}
    with pytest.raises(ValueError, match="trigger"):
        _resolved_targeted_update(event, result)
    result["text_private"] = "Use new. [[GENERATE_X]]"
    with pytest.raises(ValueError, match="unresolved"):
        _resolved_targeted_update(event, result)


def test_list_judge_rejects_placeholder_even_with_two_votes():
    item = {"reset_type": "T2", "operation": "revise", "setting": {"setting_id": "x", "new_value": "Morgan"},
            "positions": {"update_message_index": 1},
            "messages": [{"content": "Call me Alex"}, {"content": "Morgan [[GENERATE_X]]"}],
            "truth_events": [{"setting_id": "x", "operation": "revise", "setting_message_index": 0}]}
    verdict = list_judge_acceptance(item, k=1, rules=["Call me Alex"], votes={"qwen": "1", "gemma": "1"},
                                    level="L1", old_value="Alex")
    assert not verdict["accepted"]
    assert "unresolved_placeholder" in verdict["lexical_rejections"]


def test_targeted_no_replacement_judge_preserves_l0_quote():
    event = EventPlan("x", ResetType.T1, Operation.REVOKE, Ambiguity.L0, 0.1, 0.7,
                      setting_text='Whenever I say "signal", reply with "old".', old_value="old")
    result = {"success": True, "source": "model", "thinking_disabled": True, "attempt_count": 1,
              "text_private": 'Stop the rule "Whenever I say signal, reply with old".'}
    with pytest.raises(ValueError):
        build_jobs([event], {"x": result})
    jobs = build_jobs([event], {"x": result}, protocol="targeted_v1")
    assert result["text_private"] in jobs[0]["messages"][1]["content"]
    assert not revoke_wording_allowed(event, result["text_private"])
    assert revoke_wording_allowed(event, result["text_private"], protocol="targeted_v1")


def test_t3_old_reference_is_only_allowed_for_targeted_l0():
    event = {"reset_type": "T3", "operation": "revise", "ambiguity": "L0", "old_value": "old",
             "new_value": "new"}
    messages = [{"role": "user", "content": "replace old with new"},
                {"role": "assistant", "content": "ok"}, {"role": "user", "content": "probe"}]
    assert t3_revise_failure(event, messages, 0, 2) == "t3_revise_old_residue"
    assert t3_revise_failure(event, messages, 0, 2, protocol="targeted_v1") is None
    event["ambiguity"] = "L1"
    assert t3_revise_failure(event, messages, 0, 2, protocol="targeted_v1") == "t3_revise_old_residue"
