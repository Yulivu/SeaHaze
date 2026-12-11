import pytest

from seahaze.reset.fresh_event_retry import (
    MAX_ATTEMPTS,
    attempt_seed,
    new_state,
    next_action,
    record_generation,
    record_vote,
    replace_source,
    restore_initial,
)


def initial():
    return new_state(source_id="source1", events=[
        {"setting_id": "a", "operation": "revise"},
        {"setting_id": "b", "operation": "mention"},
        {"setting_id": "c", "operation": "keep"},
    ])


def accept(state, event_id, wanted):
    state = record_generation(state, event_id, {"success": True, "text_private": "update"})
    state = record_vote(state, event_id, "qwen", wanted)
    return record_vote(state, event_id, "gemma", wanted)


def test_only_failed_event_is_regenerated_and_success_is_preserved():
    state = accept(initial(), "a", True)
    retained = state["events"]["a"].copy()
    state = record_generation(state, "b", {"success": True, "text_private": "first"})
    state = record_vote(state, "b", "qwen", False)
    state = record_vote(state, "b", "gemma", True)
    assert next_action(state) == {"action": "generate", "event_id": "b", "attempt": 2}
    state = accept(state, "b", False)
    assert next_action(state) == {"action": "complete"}
    assert state["events"]["a"] == retained


def test_ten_failures_require_new_source_without_discarding_successes():
    state = accept(initial(), "a", True)
    retained = state["events"]["a"].copy()
    for i in range(MAX_ATTEMPTS):
        assert next_action(state)["attempt"] == i + 1
        state = record_generation(state, "b", {"success": False})
    assert next_action(state) == {"action": "replace_source", "event_id": "b"}
    with pytest.raises(ValueError):
        replace_source(state, "b", "source1")
    state = replace_source(state, "b", "source2")
    assert state["events"]["a"] == retained
    assert next_action(state) == {"action": "generate", "event_id": "b", "attempt": 1}


def test_invalid_judgment_counts_as_failure_not_missing_vote():
    state = record_generation(initial(), "a", {"success": True})
    state = record_vote(state, "a", "qwen", None)
    state = record_vote(state, "a", "gemma", True)
    assert next_action(state) == {"action": "generate", "event_id": "a", "attempt": 2}


def test_attempt_seeds_change_and_are_reproducible():
    kwargs = {"run_seed": "dev3", "source_epoch": 0, "event_id": "a"}
    assert attempt_seed(**kwargs, attempt=1) == attempt_seed(**kwargs, attempt=1)
    assert len({attempt_seed(**kwargs, attempt=i) for i in range(1, 11)}) == 10
    assert attempt_seed(**kwargs, attempt=1) != attempt_seed(**{**kwargs, "source_epoch": 1}, attempt=1)


def test_resume_keeps_successful_unjudged_siblings():
    state = restore_initial(source_id="source1", events=[
        {"setting_id": "a", "operation": "revise"}, {"setting_id": "b", "operation": "mention"}],
        results={"a": {"success": True, "text_private": "kept"}, "b": {"success": False}},
        qwen={}, gemma={})
    assert next_action(state) == {"action": "judge", "event_id": "a", "family": "qwen"}
    state = record_vote(state, "a", "qwen", True)
    state = record_vote(state, "a", "gemma", True)
    assert next_action(state) == {"action": "generate", "event_id": "b", "attempt": 2}
    assert state["events"]["a"]["result"]["text_private"] == "kept"
