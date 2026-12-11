import pytest

from scripts.reset_p13_detector_engine import prepare_histories
from seahaze.reset.p13_detector_truth import build_history_truth, coverage_counts, require_complete_truth


def data():
    messages = [{"role": "system", "content": "role"}, {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"}, {"role": "user", "content": "second"},
                {"role": "assistant", "content": "ok"}, {"role": "user", "content": "change"},
                {"role": "assistant", "content": "ok"}, {"role": "user", "content": "question"}]
    return [{"item_id": "one", "base_id": "base", "r_count": 2, "messages": messages,
             "operation": "revise", "reset_type": "T1", "setting": {"setting_id": "a"},
             "positions": {"setting_message_index": 1, "update_message_index": 5}, "event_positions": [
                 {"setting_id": "a", "setting_message_index": 1, "update_message_index": 5},
                 {"setting_id": "b", "setting_message_index": 3, "update_message_index": None},
             ]}]


def test_unknown_operations_fail_closed():
    items = data()
    histories, mapping = prepare_histories(items)
    truth = build_history_truth(items, histories, mapping)
    assert coverage_counts(truth) == {"histories": 1, "events": 2, "keep": 0, "mention": 0,
                                      "revoke": 0, "revise": 1, "unknown": 1}
    with pytest.raises(ValueError, match="incomplete"):
        require_complete_truth(truth)
    second = {**items[0], "item_id": "two", "operation": "keep", "reset_type": "T2",
              "setting": {"setting_id": "b"}, "positions": {"setting_message_index": 3}}
    histories, mapping = prepare_histories([*items, second])
    truth = build_history_truth([*items, second], histories, mapping)
    require_complete_truth(truth)
    assert coverage_counts(truth)["keep"] == 1


def test_conflicting_labels_and_history_positions_rejected():
    item = data()[0]
    conflicting = {**item, "item_id": "two", "operation": "mention"}
    histories, mapping = prepare_histories([item, conflicting])
    with pytest.raises(ValueError, match="conflicting"):
        build_history_truth([item, conflicting], histories, mapping)


def test_same_base_and_setting_id_do_not_leak_labels_between_histories():
    first = data()[0]
    other = {**first, "item_id": "other", "messages": [dict(message) for message in first["messages"]],
             "operation": "keep", "setting": {"setting_id": "b"},
             "positions": {"setting_message_index": 3, "update_message_index": None}}
    other["messages"][2]["content"] = "different history"
    histories, mapping = prepare_histories([first, other])
    truth = build_history_truth([first, other], histories, mapping)
    assert coverage_counts(truth)["unknown"] == 2
    assert truth[1]["events"][0]["operation"] is None


def test_focus_position_must_match_event_position():
    item = data()[0]
    item["positions"]["update_message_index"] = 3
    histories, mapping = prepare_histories([item])
    with pytest.raises(ValueError, match="different event"):
        build_history_truth([item], histories, mapping)


def test_source_must_cover_selected_records_and_match_history():
    selected = data()
    second = {**selected[0], "item_id": "other-probe", "operation": "keep", "reset_type": "T2",
              "setting": {"setting_id": "b"},
              "positions": {"setting_message_index": 3, "update_message_index": None}}
    histories, mapping = prepare_histories(selected)
    truth = build_history_truth(selected, histories, mapping, source_items=[*selected, second])
    require_complete_truth(truth)
    assert coverage_counts(truth)["keep"] == 1
    changed = {**selected[0], "operation": "mention"}
    with pytest.raises(ValueError, match="exactly cover"):
        build_history_truth(selected, histories, mapping, source_items=[changed, second])
    altered = {**second, "event_positions": [*second["event_positions"]]}
    altered["event_positions"][1] = {**altered["event_positions"][1], "update_message_index": 5}
    with pytest.raises(ValueError, match="inconsistent"):
        build_history_truth(selected, histories, mapping, source_items=[*selected, altered])
