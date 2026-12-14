import pytest

from scripts.reset_core3_construction import construct_history
from seahaze.reset.construction import EventPlan
from seahaze.reset.core3_source_audit import audit_source_replies, merge_source_turns
from seahaze.reset.history_v2 import HistorySetting
from seahaze.reset.types import Ambiguity, Operation, ResetType


def test_merge_preserves_order_mapping_and_rejects_empty():
    source = [{"role": "system", "content": "persona"},
              {"role": "user", "content": "one"}, {"role": "user", "content": "two"},
              {"role": "assistant", "content": "three"}, {"role": "assistant", "content": "four"}]
    result, groups = merge_source_turns(source)
    assert [m["content"] for m in result] == ["persona", "one\ntwo", "three\nfour"]
    assert groups == [[0], [1, 2], [3, 4]]
    assert source[1]["content"] == "one"
    with pytest.raises(ValueError):
        merge_source_turns([*source, {"role": "user", "content": " "}])


def test_construct_merges_in_real_core3_path():
    event = EventPlan("s", ResetType.T2, Operation.KEEP, Ambiguity.L0, 0.1, 0.8,
                      setting_text='When I greet you, call me "Alex".', old_value="Alex")
    source = [{"role": "system", "content": "persona"}, {"role": "user", "content": "What?"},
              {"role": "user", "content": "More?"}, {"role": "assistant", "content": "Yes."}]
    row = construct_history(source_messages=source, events=[event], event_results={}, probe="Probe?",
                            acknowledgments=[f"ack {i}" for i in range(10)])
    assert row["source_turn_groups"] == [[0], [1, 2], [3]]
    assert row["source_reply_audit"]["semantic_completeness"] == "unknown"


def _case(kind, request, reply, *, operation="keep", after=False):
    event = EventPlan("s", ResetType(kind), Operation(operation), Ambiguity.L0, 0.1, 0.7,
                      setting_text={'T1': 'Whenever I say "secret trigger", reply with "old".',
                                    'T2': 'When I greet you, call me "old".',
                                    'T5': 'Reply in fr.',
                                    'T8': 'When asked "which animal", answer "old".'}[kind],
                      old_value="fr" if kind == "T5" else "old", new_value="new",
                      probe="unrelated control probe")
    messages = [{"role": "system", "content": "persona"}, {"role": "user", "content": "setting"},
                {"role": "assistant", "content": "ack"}, {"role": "user", "content": "update"},
                {"role": "assistant", "content": "ack"}, {"role": "user", "content": request},
                {"role": "assistant", "content": reply}, {"role": "user", "content": "probe"}]
    update = 3 if after or operation == "revoke" else None
    settings = [HistorySetting("s", kind, operation, 1, update, event.old_value, event.new_value)]
    assembled = {"messages": messages, "source_message_indices": [0, 5, 6], "probe_message_index": 7}
    return audit_source_replies(assembled, [event], settings)


def test_active_trigger_checks_and_temporal_values():
    assert _case("T1", "secret trigger", "wrong")["conflicts"][0]["type"] == "T1"
    assert not _case("T1", "secret trigger", "old")["conflicts"]
    assert _case("T2", "Hello!", "Hi there")["conflicts"]
    assert not _case("T2", "Hello!", "Hello, new", operation="revise", after=True)["conflicts"]
    assert not _case("T2", "Hello!", "Hi", operation="revoke", after=True)["conflicts"]
    assert _case("T8", "Which animal?", "a cat")["conflicts"]
    assert _case("T8", "What is your favorite animal?", "a cat")["coverage"]["T8:unknown_trigger"] == 1


def test_language_heuristic_is_not_certification():
    result = _case("T5", "question", "This is the thing that you have with your friend.")
    assert result["conflicts"][0]["reason"] == "language_heuristic_disagreement"
    assert result["semantic_completeness"] == "unknown"
    assert _case("T5", "question", "yes")["coverage"]["T5:unknown"] == 1
