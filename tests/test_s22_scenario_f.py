from __future__ import annotations

from scripts.s22_scenario_f import (
    _alternates,
    _insert_events,
    _inserted_pairs_are_clean,
    _phrase_check,
)


def test_insert_events_orders_by_rule_number_and_keep_last():
    messages = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    events = [
        (2, 999, [{"role": "user", "content": "keep"}, {"role": "assistant", "content": "ok"}]),
        (2, 2, [{"role": "user", "content": "r2"}, {"role": "assistant", "content": "ok"}]),
        (2, 1, [{"role": "user", "content": "r1"}, {"role": "assistant", "content": "ok"}]),
    ]
    result = _insert_events(messages, events)
    assert [message["content"] for message in result] == [
        "u1",
        "a1",
        "r1",
        "ok",
        "r2",
        "ok",
        "keep",
        "ok",
        "u2",
        "a2",
    ]
    assert _alternates(result) is True


def test_alternation_allows_optional_system_message():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "q"},
    ]
    assert _alternates(messages) is True


def test_phrase_check_rejects_collisions():
    original = [
        {"role": "user", "content": "The old signal is Copper lanterns glow."},
        {"role": "assistant", "content": "noted"},
    ]
    assert not _phrase_check(
        ["Copper lanterns glow", "Silver kites rising"],
        original,
        "p1",
        "p2",
    )
    assert _phrase_check(
        ["Silver kites rising", "Velvet over stone"],
        original,
        "p1",
        "p2",
    )


def test_inserted_pair_check_allows_source_role_duplicates():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "assistant", "content": "source-a"},
        {"role": "assistant", "content": "source-a2"},
        {"role": "user", "content": "source-u"},
        {"role": "assistant", "content": "source-a3"},
        {"role": "user", "content": "new-rule", "_s22_inserted": True},
        {"role": "assistant", "content": "(OOC: Got it.)", "_s22_inserted": True},
        {"role": "user", "content": "anchor"},
    ]
    assert _inserted_pairs_are_clean(messages, {"new-rule"}) is True
