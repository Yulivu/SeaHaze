import copy

import pytest

from seahaze.reset.history_p7 import rewrite_p7_history


def make_item():
    return {
        "r_count": 2,
        "setting": {"setting_id": "s0"},
        "messages": [
            {"role": "system", "content": "A character"},
            {"role": "user", "content": "A T1 setting"},
            {"role": "assistant", "content": "Okay."},
            {"role": "user", "content": "A T3 setting"},
            {"role": "assistant", "content": "Okay."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "A response."},
            {"role": "user", "content": "Revoke T3"},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Again"},
            {"role": "assistant", "content": "Another response."},
            {"role": "user", "content": "A T1 probe"},
        ],
        "event_positions": [
            {"setting_id": "s0", "setting_message_index": 1, "update_message_index": None},
            {"setting_id": "s1", "setting_message_index": 3, "update_message_index": 7},
        ],
        "p7_history_settings": [
            {"setting_id": "s0", "reset_type": "T1", "operation": "keep", "setting_index": 1,
             "update_index": None, "old_value": "old", "new_value": "new"},
            {"setting_id": "s1", "reset_type": "T3", "operation": "revoke", "setting_index": 3,
             "update_index": 7, "old_value": "prefix", "new_value": "other"},
        ],
    }


def test_rewrites_nonfocus_t3_for_its_active_period_only():
    item = make_item()
    before = copy.deepcopy(item)
    result = rewrite_p7_history(item)
    assert result["messages"][6]["content"] == "prefix A response."
    assert result["messages"][10]["content"] == "Another response."
    assert result["messages"][-1] == item["messages"][-1]
    assert result["p7_history_version"] == "v2" and item == before


@pytest.mark.parametrize("corruption", ["missing", "incomplete", "mismatch", "illegal"])
def test_missing_or_invalid_history_metadata_is_rejected(corruption):
    item = make_item()
    if corruption == "missing":
        del item["p7_history_settings"]
    elif corruption == "incomplete":
        item["p7_history_settings"].pop()
    elif corruption == "mismatch":
        item["p7_history_settings"][1]["setting_index"] = 5
    else:
        item["p7_history_settings"][1]["reset_type"] = "T7"
    with pytest.raises(ValueError):
        rewrite_p7_history(item)
