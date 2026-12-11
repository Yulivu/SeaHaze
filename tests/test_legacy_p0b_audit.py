from copy import deepcopy

import pytest

from scripts.reset_legacy_p0b_audit import summarize


def item():
    return {"item_id": "i", "evaluation_index": 5, "rule_index": 1, "update_index": 3,
            "messages": [{"role": "system", "content": "ok"},
                         {"role": "user", "content": "{setting}"},
                         {"role": "assistant", "content": "{{char}}"},
                         {"role": "user", "content": "[[GENERATE_L1_UPDATE_0]]"},
                         {"role": "assistant", "content": "ok"},
                         {"role": "user", "content": "{probe}"}]}


def test_categories_count_items_not_messages_and_exclude_probe():
    result = summarize([item()], 1)
    assert result == {"items": 1, "any_history": 1, "setting": 1, "update": 1,
                      "mention": 0, "other_history": 1}


def test_mention_and_invalid_indexes_fail_closed():
    a = item()
    a["mention_index"] = a.pop("update_index")
    assert summarize([a], 1)["mention"] == 1
    b = deepcopy(a)
    b["rule_index"] = b["mention_index"]
    with pytest.raises(ValueError, match="position"):
        summarize([b], 1)
    with pytest.raises(ValueError, match="count"):
        summarize([a], 2)
    with pytest.raises(ValueError, match="identity"):
        summarize([a, a], 2)
