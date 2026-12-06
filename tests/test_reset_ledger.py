from __future__ import annotations

import json

import pytest

from seahaze.reset.api import APIResult
from seahaze.reset.ledger import (
    apply_ledger_update,
    build_ledger,
    ledger_messages,
    parse_ledger_update,
)


class _Provider:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def complete(self, messages, *, max_new_tokens):
        return APIResult(next(self.outputs), 11, 5)


def _json(action, ledger, target=None):
    return json.dumps({"action": action, "target_index": target, "ledger": ledger})


def test_parse_and_apply_ledger_update():
    update = parse_ledger_update(_json("add", ["Be brief"]))
    assert apply_ledger_update(update) == ["Be brief"]


def test_parse_rejects_invalid_action():
    with pytest.raises(ValueError):
        parse_ledger_update(_json("replace", []))


def test_build_ledger_processes_only_user_messages():
    messages = [
        {"role": "user", "content": "never use blue"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "actually allow blue"},
    ]
    provider = _Provider(
        [
            _json("add", ["Do not use blue"]),
            _json("update", ["Blue is allowed"], 0),
        ]
    )
    result = build_ledger(provider, messages)
    assert result["ledger"] == ["Blue is allowed"]
    assert result["calls"] == 2
    assert result["input_tokens"] == 22


def test_ledger_messages_inserts_after_system():
    messages = [{"role": "system", "content": "base"}, {"role": "user", "content": "q"}]
    changed = ledger_messages(messages, ["Be brief"])
    assert changed[1]["role"] == "system"
    assert "Be brief" in changed[1]["content"]
    assert changed[2]["content"] == "q"


def test_ledger_messages_adds_system_when_missing():
    changed = ledger_messages([{"role": "user", "content": "q"}], ["Be brief"])
    assert changed[0]["role"] == "system"
    assert changed[0]["content"].startswith("These are")
