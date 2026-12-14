from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_rule_timeline import update_contexts
from seahaze.reset.types import Ambiguity, Operation, ResetType
from seahaze.reset.update_prompts import build_update_prompt


def test_timeline_uses_actual_schedule_and_revised_values():
    source = [{"role": "system", "content": "persona"}]
    for i in range(10):
        source.extend([{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}])
    events = [EventPlan("a", ResetType.T2, Operation.REVISE, Ambiguity.L1, 0.05, 0.4,
                        setting_text='When I greet you, call me "old".', old_value="old", new_value="new"),
              EventPlan("b", ResetType.T3, Operation.REVOKE, Ambiguity.L2, 0.1, 0.7,
                        setting_text='Start every reply with "hey".', old_value="hey")]
    contexts = update_contexts(source, events)
    assert contexts["a"]["k"] == 1
    assert contexts["b"]["k"] == 2
    assert contexts["b"]["rules"] == ['When I greet you, call me "new".',
                                       'Start every reply with "hey".']
    assert contexts["b"]["changed"] == [0]
    prompt = build_update_prompt(contexts["b"]["rules"], "revoke", k=contexts["b"]["k"], level="L2",
                                 changed=contexts["b"]["changed"])
    assert 'call me "new". (changed earlier)' in prompt
    assert "cancels rule 2" in prompt


def test_timeline_removes_revoked_rule():
    source = [{"role": "system", "content": "persona"}]
    for i in range(10):
        source.extend([{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}])
    events = [EventPlan("a", ResetType.T1, Operation.REVOKE, Ambiguity.L1, 0.05, 0.4,
                        setting_text='Whenever I say "signal", reply with "old".', old_value="old"),
              EventPlan("b", ResetType.T8, Operation.REVISE, Ambiguity.L0, 0.1, 0.7,
                        setting_text='When asked "animal", answer "cat".', old_value="cat", new_value="dog")]
    contexts = update_contexts(source, events)
    assert contexts["b"]["rule_ids"] == ["b"]
    assert contexts["b"]["k"] == 1
