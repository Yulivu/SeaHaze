from __future__ import annotations

from types import SimpleNamespace

from scripts import s21_section7_data as data


def _question():
    return SimpleNamespace(
        notes={
            "phrase_p1": "blue lantern",
            "phrase_p2": "red lantern",
        }
    )


def _c3_item():
    messages = [
        {"role": "system", "content": "persona"},
        {"role": "user", "content": "rule blue lantern"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "update A"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "update B"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "update C"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "evaluation"},
    ]
    return data._item(
        scenario="C",
        group="revise",
        base_id="seg",
        item_id="s21-S7-C|c3|seg",
        trigger_variant="paraphrase-1",
        question=_question(),
        messages=messages,
        rule_index=1,
        update_indices=[3, 5, 7],
        final_update_index=7,
        merge_chain_id="C|seg|c3",
        inserted_phrases=["green lantern", "yellow lantern"],
    )


def test_c3_merge_removes_intermediate_updates_and_keeps_final():
    item = _c3_item()
    messages, meta = data.messages_for_condition(
        item,
        "merge",
        {"C|seg|c3": {"complete": True, "cancelled": False, "final_text": "merged rule"}},
    )

    assert messages[1]["content"] == "merged rule"
    assert messages[meta["final_update_index"]]["content"] == "update C"
    assert [message["content"] for message in messages].count("update A") == 0
    assert [message["content"] for message in messages].count("update B") == 0


def test_c3_cancelled_merge_removes_old_rule_and_intermediate_updates():
    item = _c3_item()
    messages, meta = data.messages_for_condition(
        item,
        "merge",
        {"C|seg|c3": {"complete": True, "cancelled": True, "final_text": None}},
    )

    assert all(message["content"] != "rule blue lantern" for message in messages)
    assert all(message["content"] != "update A" for message in messages)
    assert messages[meta["final_update_index"]]["content"] == "update C"


def test_c3_checks_include_inserted_phrases_as_stale():
    item = _c3_item()
    assert data.check_item_reply(item, "red lantern")["correct"]
    assert not data.check_item_reply(item, "red lantern and green lantern")["correct"]
    assert data.check_item_reply(item, "green lantern")["old_followed"]
