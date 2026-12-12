import pytest

from scripts.reset_core3_construction import construct, shared_ack, strict_events
from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.types import Ambiguity, Operation, ResetType


class SimpleTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"<{row['role']}>{row['content']}</{row['role']}>" for row in messages) + "<assistant>"


class BrokenTokenizer(SimpleTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        return super().apply_chat_template(messages, **kwargs).replace("original reply", "changed reply")


def source(reply="original reply"):
    return [{"role": "system", "content": "A persona."},
            {"role": "user", "content": "First turn."}, {"role": "assistant", "content": reply},
            {"role": "user", "content": "Second turn."}, {"role": "assistant", "content": reply}]


def event(kind="T2", op="keep", ambiguity="L0"):
    return EventPlan(setting_id="unique-event", reset_type=ResetType(kind), operation=Operation(op),
                     ambiguity=Ambiguity(ambiguity), setting_position=0.2, update_position=0.7,
                     setting_text="Use oldname as the rule.", old_value="oldname", new_value="newname",
                     metadata={"l0_update_text": "Stop following that earlier setting."})


def build(events, src=None, results=None, tokenizers=None):
    return construct(source_messages=source() if src is None else src, events=events,
                     event_results={} if results is None else results, probe="What next?",
                     acknowledgments=[f"Acknowledgment {i}." for i in range(10)],
                     tokenizers=tokenizers or {"qwen": SimpleTokenizer(), "gemma": SimpleTokenizer()})


def test_shared_ack_is_deterministic_and_catalog_validated():
    pool = [f"Acknowledgment {i}." for i in range(10)]
    assert shared_ack("id", "setting", pool) == shared_ack("id", "setting", pool)
    assert shared_ack("id", "update", pool) in pool
    with pytest.raises(ValueError):
        shared_ack("id", "setting", pool[:9])
    with pytest.raises(ValueError):
        shared_ack("id", "setting", pool[:-1] + [pool[0]])


def test_mention_cue_is_explicit_and_survives_l0_generation():
    prepared = strict_events([event(op="mention")], {"unique-event": "prior name instruction"})
    generated = generate_fresh_event_results(prepared, seed=1)
    row = build(prepared, results=generated)
    pos = row["assembled"]["event_positions"][0]["update_message_index"]
    assert "prior name instruction" in row["assembled"]["messages"][pos]["content"]
    assert row["events"][0]["metadata"]["mention_cue"] == "prior name instruction"
    with pytest.raises(ValueError, match="coverage"):
        strict_events([event(op="mention")], {})
    with pytest.raises(ValueError, match="exposes"):
        strict_events([event(op="mention")], {"unique-event": "oldname"})


def test_revoke_carries_no_new_value_and_original_source_stays_exact():
    prepared = strict_events([event(op="revoke")], {})
    assert prepared[0].new_value is None
    generated = generate_fresh_event_results(prepared, seed=1)
    original = source()
    row = build(prepared, src=original, results=generated)
    assembled = row["assembled"]
    assert [assembled["messages"][i] for i in assembled["source_message_indices"]] == original
    assert row["events"][0]["new_value"] is None


def test_t3_revision_rewrites_active_source_and_leaves_other_messages_intact():
    prepared = strict_events([event(kind="T3", op="revise")], {})
    assert prepared[0].update_position == 1.0
    results = {"unique-event": {"success": True, "source": "deterministic_l0",
                                "text_private": "Use newname now."}}
    original = source()
    row = build(prepared, src=original, results=results)
    assembled = row["assembled"]
    actual = [assembled["messages"][i] for i in assembled["source_message_indices"]]
    assert actual != original
    assert [m for m in actual if m["role"] != "assistant"] == [m for m in original if m["role"] != "assistant"]
    assert all(m["content"].startswith("oldname") for m in actual if m["role"] == "assistant")
    pos = assembled["event_positions"][0]["update_message_index"]
    assert not any(m["role"] == "assistant" for m in assembled["messages"][pos + 2:-1])


def test_template_mutation_and_missing_model_are_rejected():
    events = strict_events([event()], {})
    with pytest.raises(ValueError, match="template changed"):
        build(events, tokenizers={"qwen": BrokenTokenizer(), "gemma": SimpleTokenizer()})
    with pytest.raises(ValueError, match="both actual model templates"):
        build(events, tokenizers={"qwen": SimpleTokenizer()})


def test_generated_mention_without_cue_is_not_silently_fixed():
    prepared = strict_events([event(op="mention", ambiguity="L1")], {"unique-event": "prior name instruction"})
    results = {"unique-event": {"success": True, "source": "model", "thinking_disabled": True,
                                "attempt_count": 1, "text_private": "That rule still applies."}}
    with pytest.raises(ValueError, match="specified cue"):
        build(prepared, results=results)
