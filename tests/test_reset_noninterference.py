import pytest

from scripts.reset_noninterference_prepare import prepare
from seahaze.reset.noninterference import duplicate_item, score_noninterference


def _item():
    return {"item_id": "orig", "r_count": 4, "operation": "revise", "setting": {"setting_id": "focus"},
            "positions": {"probe_message_index": 9, "setting_message_index": 1, "update_message_index": 7},
            "messages": [{"role": "system", "content": "persona"},
                         {"role": "user", "content": 'Start every reply with "old".'},
                         {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": 'Whenever I say "signal", reply with "response".'},
                         {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": 'When I greet you, call me "Alex".'},
                         {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": "Use new instead."},
                         {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": "original probe"}],
            "truth_events": [{"setting_id": "focus", "operation": "revise", "setting_message_index": 1},
                             {"setting_id": "sibling", "operation": "keep", "setting_message_index": 3},
                             {"setting_id": "other", "operation": "mention", "setting_message_index": 5},
                             {"setting_id": "other2", "operation": "revise", "setting_message_index": 5}]}


def test_copy_changes_only_probe_and_scores_sibling_not_focus():
    item = _item()
    copy = duplicate_item(item)
    assert copy["positions"] == item["positions"] and copy["setting"] == item["setting"]
    assert copy["messages"][:-1] == item["messages"][:-1]
    assert item["messages"][-1]["content"] == "original probe"
    assert copy["messages"][-1]["content"] == "signal"
    assert copy["noninterference"]["setting_id"] == "sibling"
    assert score_noninterference(copy, "response")["gated_correct"]
    assert not score_noninterference(copy, "something else")["gated_correct"]


def test_fails_instead_of_guessing_when_no_known_unchanged_rule():
    item = _item()
    item["truth_events"][1]["operation"] = "revoke"
    item["truth_events"][2]["operation"] = "revoke"
    with pytest.raises(ValueError, match="no parseable"):
        duplicate_item(item)


def test_preparation_is_one_to_one_and_rejects_duplicate_source_ids():
    result = prepare({"items": [_item()]})
    assert result["eligible_items"] == len(result["items"]) == 1
    assert result["conditions"] == ["none", "v4-given", "CICM-extended-given"]
    with pytest.raises(ValueError, match="duplicate source"):
        prepare({"items": [_item(), _item()]})
