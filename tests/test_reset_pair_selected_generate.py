import pytest

from scripts.reset_pair_selected_generate import selected_rule, selection


def test_selection_is_thresholded_and_does_not_use_gold():
    item = {"operation": "mention", "messages": [{"role": "system"}, {"role": "user"},
            {"role": "assistant"}, {"role": "user"}, {"role": "user"}],
            "positions": {"setting_message_index": 99}}
    row = {"accepted": True, "best": {"old_index": 1, "update_index": 3}}
    assert selection(item, row) == {"old_index": 1, "update_index": 3}
    item["operation"] = "revise"
    assert selection(item, row) == {"old_index": 1, "update_index": 3}
    row["accepted"] = False
    assert selection(item, row) is None
    row["accepted"] = True
    row["best"]["update_index"] = 4
    with pytest.raises(ValueError):
        selection(item, row)


def test_selected_rule_uses_only_predicted_positions_and_auto_span():
    messages = [{"role": "system"}, {"role": "user"}, {"role": "assistant"},
                {"role": "user"}, {"role": "assistant"}, {"role": "user"}]
    prepared = {"message_token_spans": [(0, 2), (2, 8), (8, 10), (10, 15), (15, 18), (18, 21)]}
    rule = selected_rule({"old_index": 1, "update_index": 3}, messages, prepared, (4, 7))
    assert rule["action"] == [4, 5, 6]
    assert rule["update"] == [10, 11, 12, 13, 14]
    assert selected_rule(None, messages, prepared, None) is None
    with pytest.raises(ValueError):
        selected_rule({"old_index": 1, "update_index": 3}, messages, prepared, (1, 7))
    with pytest.raises(ValueError):
        selected_rule({"old_index": 1, "update_index": 5}, messages, prepared, (4, 7))
