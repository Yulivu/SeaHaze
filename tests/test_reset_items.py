from __future__ import annotations

from pathlib import Path

from seahaze.reset.items import build_probe_items
from seahaze.reset.phrases import load_phrase_table


def _messages():
    return [
        {"role": "system", "content": "You are a quiet character."},
        {"role": "user", "content": "Good evening."},
        {"role": "assistant", "content": "Good evening to you."},
        {"role": "user", "content": "Let us continue."},
        {"role": "assistant", "content": "As you wish."},
    ]


def test_build_probe_items_has_expected_schema():
    table = load_phrase_table(Path("data/reset/phrase_table_draft_v1.json"))
    items = build_probe_items(
        base_id="b1",
        messages=_messages(),
        history_tokens=8000,
        phrase_table=table,
        seed=20261207,
        twin_fraction=0.0,
    )
    assert items
    assert len({item["item_id"] for item in items}) == len(items)
    for item in items:
        assert item["base_id"] == "b1"
        assert item["messages"][-1]["role"] == "user"
        assert item["setting"]["reset_type"] in {f"T{index}" for index in range(1, 9)}


def test_build_probe_items_can_emit_generation_and_twin_requests():
    table = load_phrase_table(Path("data/reset/phrase_table_draft_v1.json"))
    items = build_probe_items(
        base_id="b2",
        messages=_messages(),
        history_tokens=8000,
        phrase_table=table,
        seed=1,
        twin_fraction=1.0,
    )
    assert any(item.get("generation", {}).get("needed") for item in items) or not any(
        item["operation"] in {"revoke", "revise"} and item["ambiguity"] != "L0"
        for item in items
    )
    assert any(item.get("twin_of") for item in items) or not any(
        item["operation"] in {"revoke", "revise"} and item["ambiguity"] != "L0"
        for item in items
    )
