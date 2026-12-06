from __future__ import annotations

import pytest

from seahaze.reset.conditions import condition_messages, explicit_messages, given_positions


def _item():
    return {
        "operation": "revise",
        "messages": [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "softly"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "make it different"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "probe"},
        ],
        "positions": {"setting_message_index": 1, "update_message_index": 3, "probe_message_index": 5},
        "l0_update_text_private": "Use warmly from now on.",
    }


def test_explicit_replaces_update_message():
    messages = explicit_messages(_item())
    assert messages[3]["content"] == "Use warmly from now on."


def test_explicit_rejects_keep():
    item = _item()
    item["operation"] = "keep"
    with pytest.raises(ValueError):
        explicit_messages(item)


def test_condition_messages_latest_and_ledger():
    latest = condition_messages(_item(), "latest")
    assert latest[0]["role"] == "system"
    assert latest[0]["content"].startswith("If the user changes")
    ledger = condition_messages(_item(), "ledger", ledger=["Be brief"])
    assert any("Be brief" in message["content"] for message in ledger)


def test_given_positions():
    assert given_positions(_item()) == {"setting_message_index": 1, "update_message_index": 3}
