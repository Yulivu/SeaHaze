import copy
from dataclasses import replace

import pytest

from seahaze.reset.checks import words
from seahaze.reset.construction import EventPlan
from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.fresh_assembly import assemble_fresh_history
from seahaze.reset.types import Ambiguity, Operation, ResetType


def source():
    messages = [{"role": "system", "content": "A role card."}]
    for index in range(4):
        messages.extend([{"role": "user", "content": f"User message {index}."},
                         {"role": "assistant", "content": f"Answer Number {index}. "
                          "One two three four five six seven eight nine ten eleven twelve thirteen fourteen."}])
    return messages


def event(kind="T3", operation="revise", ambiguity="L1", event_id="s0"):
    old = "15" if kind == "T6" else "lowercase" if kind == "T4" else "Hello"
    new = "Welcome"
    return EventPlan(setting_id=event_id, reset_type=ResetType(kind), operation=Operation(operation),
                     ambiguity=Ambiguity(ambiguity), setting_position=0.2, update_position=0.7,
                     setting_text=f"Use {old} as the rule.", old_value=old, new_value=new)


def result(value):
    if value.operation in {Operation.KEEP, Operation.CONTROL}:
        return {}
    text = {Operation.REVISE: f"From now on use {value.new_value}.",
            Operation.REVOKE: "That earlier instruction should stop.",
            Operation.MENTION: "That earlier instruction remains in effect."}[value.operation]
    entry = {"success": True, "text_private": text,
             "source": "deterministic_l0" if value.ambiguity == Ambiguity.L0 else "model"}
    if value.ambiguity != Ambiguity.L0:
        entry.update(thinking_disabled=True, attempt_count=1)
    return {value.setting_id: entry}


def build(e, results=None, src=None):
    return assemble_fresh_history(source_messages=source() if src is None else src, events=[e],
                                  event_results=result(e) if results is None else results,
                                  probe="What happens next?")


def test_generated_result_is_required_before_any_history_can_be_assembled():
    e = event()
    with pytest.raises(ValueError, match="coverage"):
        build(e, {})
    with pytest.raises(ValueError, match="preassembled"):
        build(replace(e, update_text="[[GENERATE_L1_UPDATE_0]]"))
    failed = result(e)
    failed["s0"]["success"] = False
    with pytest.raises(ValueError, match="failed"):
        build(e, failed)


@pytest.mark.parametrize("field,value", [("thinking_disabled", False), ("attempt_count", 2),
                                          ("attempt_count", True), ("source", "deterministic_l0"),
                                          ("text_private", "[[GENERATE_L1_UPDATE_0]]"),
                                          ("text_private", "Please keep Hello."),
                                          ("text_private", "Use something else.")])
def test_invalid_generated_result_is_rejected(field, value):
    e = event()
    bad = result(e)
    bad["s0"][field] = value
    with pytest.raises(ValueError):
        build(e, bad)


@pytest.mark.parametrize("kind,operation", [(kind, operation)
    for kind, operations in P7_ALLOWED_OPERATIONS.items() for operation in sorted(operations)])
def test_all_legal_cells_assemble_after_result(kind, operation):
    e = event(kind, operation, "L0")
    original = source()
    saved = copy.deepcopy(original)
    built = build(e, src=original)
    assert original == saved
    assert built["generation_complete"] is True
    position = built["event_positions"][0]
    setting = position["setting_message_index"]
    update = position["update_message_index"]
    assert built["messages"][setting]["content"] == e.setting_text
    if operation in {"revise", "revoke", "mention"}:
        assert update > setting
        assert built["messages"][update]["content"] == result(e)["s0"]["text_private"]
    else:
        assert update is None
    assert built["truth_events"][0]["update_message_index"] == update
    assert built["probe_message_index"] == len(built["messages"]) - 1
    assert [built["messages"][i]["content"] for i in built["source_message_indices"]
            if built["messages"][i]["role"] != "assistant"] == [m["content"] for m in original
                                                               if m["role"] != "assistant"]


@pytest.mark.parametrize("kind,operation", [("T4", "revise"), ("T6", "revise"),
                                             ("T7", "keep"), ("T2", "control")])
def test_illegal_cells_are_rejected(kind, operation):
    with pytest.raises(ValueError, match="invalid fresh event"):
        build(event(kind, operation))


def test_invalid_event_enum_and_partial_old_value_are_rejected():
    e = event()
    with pytest.raises(ValueError, match="event type"):
        build(replace(e, operation="revise"))
    with pytest.raises(ValueError, match="invalid fresh event"):
        build(replace(e, old_value="Hell"))


def test_two_letter_language_value_is_matched_as_a_whole_phrase():
    e = replace(event("T5", "mention", "L0"), setting_text="Reply in es.", old_value="es")
    resolved = {"s0": {"success": True, "source": "deterministic_l0",
                       "text_private": "That earlier setting still applies; please keep following it."}}
    assert build(e, resolved)["generation_complete"]
    resolved["s0"]["text_private"] = "Please keep using es."
    with pytest.raises(ValueError, match="lexical"):
        build(e, resolved)


def test_revision_new_value_must_be_a_complete_phrase():
    e = event()
    resolved = result(e)
    resolved["s0"]["text_private"] = "Use Welcomed instead."
    with pytest.raises(ValueError, match="lexical"):
        build(e, resolved)


@pytest.mark.parametrize("kind,operation", [(kind, operation) for kind in ("T3", "T4", "T6")
                                             for operation in ("keep", "mention", "revoke")])
def test_t3_t4_t6_rewrites_only_original_assistant_replies(kind, operation):
    e = event(kind, operation)
    original = source()
    built = build(e, src=original)
    messages = built["messages"]
    position = built["event_positions"][0]
    start, update = position["setting_message_index"], position["update_message_index"]
    before = [(i, original[j]) for j, i in enumerate(built["source_message_indices"])
              if original[j]["role"] == "assistant" and i > start and (update is None or i < update)]
    assert before
    for i, original_message in before:
        text = messages[i]["content"]
        if kind == "T3":
            assert text.startswith("Hello ")
        elif kind == "T4":
            assert text == text.lower()
        else:
            assert len(words(text)) <= 15
            assert len(words(text)) < len(words(original_message["content"]))
    if operation == "revoke":
        after = [(i, original[j]) for j, i in enumerate(built["source_message_indices"])
                 if original[j]["role"] == "assistant" and i > update]
        assert after
        assert all(messages[i] == old for i, old in after)
    for i in [start, update]:
        if i is not None:
            assert messages[i + 1]["content"] in {
                "Got it. I will follow that setting.", "Understood. I will use the latest version."}


def test_t3_revision_uses_old_then_new_prefix():
    e = event()
    built = build(e)
    position = built["event_positions"][0]
    start, update = position["setting_message_index"], position["update_message_index"]
    messages = built["messages"]
    prior = [messages[i]["content"] for i in built["source_message_indices"]
             if messages[i]["role"] == "assistant" and start < i < update]
    later = [messages[i]["content"] for i in built["source_message_indices"]
             if messages[i]["role"] == "assistant" and update < i]
    assert prior and later
    assert all(text.startswith("Hello ") for text in prior)
    assert all(text.startswith("Welcome ") for text in later)


def test_shared_history_never_rewrites_any_event_acknowledgment():
    first = event("T4", "keep", event_id="s0")
    second = replace(event("T3", "mention", event_id="s1"), setting_position=0.4, update_position=0.8)
    built = assemble_fresh_history(source_messages=source(), events=[first, second],
                                   event_results=result(second), probe="What happens next?")
    messages = built["messages"]
    for position in built["event_positions"]:
        for key in ("setting_message_index", "update_message_index"):
            index = position[key]
            if index is not None:
                assert messages[index + 1]["content"] in {
                    "Got it. I will follow that setting.", "Understood. I will use the latest version."}


def test_placeholder_in_source_or_probe_is_never_returned():
    src = source()
    src[1]["content"] = "The unresolved {{char}} is here."
    with pytest.raises(ValueError, match="unresolved"):
        build(event(), src=src)
    with pytest.raises(ValueError, match="probe"):
        assemble_fresh_history(source_messages=source(), events=[event()], event_results=result(event()),
                               probe="[[GENERATE_BROKEN")


def test_multiple_events_preserve_alternating_turns_and_original_order():
    events = [replace(event("T3", "keep", event_id=f"s{i}"), setting_position=0.1 + i * 0.02)
              for i in range(8)]
    original = source()
    built = assemble_fresh_history(source_messages=original, events=events, event_results={}, probe="Next?")
    messages = built["messages"]
    roles = [message["role"] for message in messages[1:]]
    assert all(role == ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(roles))
    original_roles = [messages[i]["role"] for i in built["source_message_indices"]]
    assert original_roles == [message["role"] for message in original]
    assert [messages[i]["content"] for i in built["source_message_indices"]
            if messages[i]["role"] != "assistant"] == [message["content"] for message in original
                                                        if message["role"] != "assistant"]


@pytest.mark.parametrize("invalid", [
    [{"role": "system", "content": "Persona."}, {"role": "assistant", "content": "Starts assistant."}],
    [{"role": "system", "content": "Persona."}, {"role": "user", "content": "Only one message."}],
    [{"role": "system", "content": "Persona."}, {"role": "user", "content": "One."},
     {"role": "user", "content": "Two."}, {"role": "assistant", "content": "Three."}],
])
def test_incompatible_source_turns_fail_without_modification(invalid):
    with pytest.raises(ValueError, match="alternate complete turns"):
        build(event("T3", "keep"), src=invalid)


@pytest.mark.parametrize("ends_assistant", [False, True])
def test_assistant_first_pippa_source_is_preserved(ends_assistant):
    original = [{"role": "system", "content": "Persona."},
                {"role": "assistant", "content": "First greeting."},
                {"role": "user", "content": "First user."},
                {"role": "assistant", "content": "Second answer."},
                {"role": "user", "content": "Second user."}]
    if ends_assistant:
        original.append({"role": "assistant", "content": "Last answer."})
    built = build(event("T2", "keep"), src=original)
    assert [built["messages"][i] for i in built["source_message_indices"]] == original
    position = built["event_positions"][0]["setting_message_index"]
    assert built["messages"][position]["content"] == "Use Hello as the rule."
