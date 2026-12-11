from copy import deepcopy

import pytest

from seahaze.reset.invalid_legacy_audit import contains_slot, summarize


def row(operation="mention"):
    return {
        "operation": operation,
        "positions": {"setting_message_index": 1, "update_message_index": 3, "probe_message_index": 5},
        "event_positions": [{"setting_message_index": 1, "update_message_index": 3}],
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "{setting}"},
            {"role": "assistant", "content": "<placeholder>"},
            {"role": "user", "content": "[[GENERATE_L1_UPDATE_0]]"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "{{user}}"},
        ],
    }


def test_counts_categories_as_items_and_excludes_probe():
    rows = [row(), row()]
    result = summarize(lambda: iter(rows))
    assert result == {"items": 2, "any_history": 2, "setting": 2, "mention": 2,
                      "update": 0, "other_history": 2, "update_or_mention_unknown": 0}


def test_conflicting_focus_metadata_is_unknown_not_guessed():
    a = row()
    b = deepcopy(a)
    b["operation"] = "revoke"
    result = summarize(lambda: iter([a, b]))
    assert result["update_or_mention_unknown"] == 2
    assert result["update"] == result["mention"] == 0


def test_bad_probe_fails_and_special_tokens_not_slots():
    bad = row()
    bad["positions"]["probe_message_index"] = 0
    with pytest.raises(ValueError, match="probe"):
        summarize(lambda: iter([bad]))
    assert not contains_slot("<|im_start|>")
    assert contains_slot("{{char}}")
