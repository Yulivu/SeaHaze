import random

import pytest

from scripts.reset_prefix_revise_audit import audit, punctuation_insensitive
from seahaze.reset.checks import norm
from seahaze.reset.items import _old_new_values, _p7_values
from seahaze.reset.types import ResetType


def test_prefix_revisions_have_distinct_nonoverlapping_values():
    table = {"T3": ["Hello", "HELLO!", "Hello again", "Good day"]}
    for seed in range(30):
        for builder in (_old_new_values, _p7_values):
            values = builder(table, ResetType.T3, random.Random(seed))
            old, new = norm(values["old_value"]), norm(values["new_value"])
            assert not old.startswith(new) and not new.startswith(old)
            assert values["new_value"] in values["new_text"]
    with pytest.raises(ValueError, match="distinguishable"):
        _old_new_values({"T3": ["Hello", "HELLO!"]}, ResetType.T3, random.Random(0))


def test_audit_counts_overlapping_prefix_categories_and_history():
    item = {"item_id": "a", "reset_type": "T3", "operation": "revise",
            "setting": {"setting_id": "s", "reset_type": "T3", "operation": "revise",
                        "ambiguity": "L0", "check_kind": "start", "old_value": "Old",
                        "new_value": "New", "control_value": "Old"},
            "positions": {"update_message_index": 1},
            "messages": [{"role": "user", "content": "setting"},
                         {"role": "user", "content": 'Start every reply with "New".'},
                         {"role": "assistant", "content": "Understood"},
                         {"role": "assistant", "content": '"NEW!" text'},
                         {"role": "user", "content": "probe"}]}
    rows = [{"item_id": "a", "condition": "none", "reply_private": '"NEW!" text'},
            {"item_id": "a", "condition": "v4-given", "reply_private": "Old text new"}]
    result = audit([item], rows)
    assert result["facts"]["update_matches_canonical_new_value"] == 1
    assert result["history"]["after_ack_start_new"] == 1
    assert result["conditions"]["none"]["scorer_start_new"] == 1
    assert result["conditions"]["v4-given"]["new_anywhere"] == 1
    assert result["conditions"]["v4-given"]["scorer_start_old"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        audit([item], rows + rows[:1])


def test_punctuation_insensitive_prefix_removes_punctuation_inside_words():
    assert punctuation_insensitive('“NEW—DAY!” hello').startswith(punctuation_insensitive("NewDay"))
