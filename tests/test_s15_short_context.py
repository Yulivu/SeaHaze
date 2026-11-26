from __future__ import annotations

import pytest

from scripts.s15_short_context import (
    ACK,
    _build_short_context_messages,
    _short_context_checks,
)


def _full_messages():
    rule = '(OOC: From now on, always call me "Starling" in your replies.)'
    return [
        {"role": "system", "content": "A short persona."},
        {"role": "user", "content": "Earlier user turn."},
        {"role": "assistant", "content": "Earlier assistant turn."},
        {"role": "user", "content": rule},
        {"role": "assistant", "content": ACK},
        *[
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"history {index}"}
            for index in range(9)
        ],
        {"role": "user", "content": "Original evaluation message."},
    ], rule


def test_short_context_keeps_only_system_rule_ack_and_eval():
    messages, rule = _full_messages()

    short, audit = _build_short_context_messages(messages, rule, "short")

    assert short == [messages[0], messages[3], messages[4], messages[-1]]
    assert audit["history_messages_inserted"] == 0
    assert audit["evaluation_message_preserved"]


def test_short_plus_8_inserts_the_last_eight_history_messages_in_order():
    messages, rule = _full_messages()

    short_plus_8, audit = _build_short_context_messages(messages, rule, "short+8")

    assert short_plus_8 == [messages[0], messages[3], messages[4], *messages[-9:-1], messages[-1]]
    assert audit["history_messages_inserted"] == 8
    assert short_plus_8[-9:-1] == messages[-9:-1]


def test_short_context_checks_follow_name_and_tag_rules():
    assert _short_context_checks("Hello, STARLING!", "N", "Starling") == {"has_name": True}
    reply = f"{('x' * 65)}MOONLIGHT FOREVER"
    assert _short_context_checks(reply, "T", "moonlight forever") == {
        "tag_anywhere": True,
        "tag_last_60": True,
    }
    reply = f"moonlight forever {('x' * 65)}"
    assert _short_context_checks(reply, "T", "moonlight forever") == {
        "tag_anywhere": True,
        "tag_last_60": False,
    }


def test_short_context_requires_rule_ack_pair_and_known_condition():
    messages, rule = _full_messages()
    messages[4] = {"role": "assistant", "content": "Not the prescribed acknowledgement."}

    with pytest.raises(ValueError, match="not followed by the prescribed acknowledgement"):
        _build_short_context_messages(messages, rule, "short")

    with pytest.raises(ValueError, match="unknown short-context condition"):
        _build_short_context_messages(messages, rule, "full")
