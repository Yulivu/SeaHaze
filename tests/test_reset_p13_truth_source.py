import copy

import pytest

from scripts.reset_p13_detector_engine import prepare_histories
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.p13_detector_truth import build_history_truth, coverage_counts
from seahaze.reset.p13_truth_source import recorded_source_items
from tests.test_reset_p13_detector_truth import data


def sources():
    first = data()[0]
    first["setting"].update(reset_type="T1", operation="revise")
    first["messages"][5]["content"] = "[[GENERATE_L1_UPDATE_0]]"
    second = copy.deepcopy(first)
    second.update(item_id="second", operation="keep", reset_type="T2")
    second["setting"] = {"setting_id": "b", "reset_type": "T2", "operation": "keep"}
    second["positions"] = {"setting_message_index": 3, "update_message_index": None}
    v1 = [copy.deepcopy(first)]
    v1[0]["messages"][5]["content"] = "change the first request"
    v2, _ = build_dev_v2(v1)
    return [first, second], v1, v2


def test_exact_replayed_source_recovers_recorded_label():
    original, v1, v2 = sources()
    combined, summary = recorded_source_items(original, v1, v2)
    histories, mapping = prepare_histories(v2)
    truth = build_history_truth(v2, histories, mapping, source_items=combined)
    assert coverage_counts(truth)["unknown"] == 0
    assert coverage_counts(truth)["keep"] == 1
    assert summary["extra_recorded_labels"] == 2


def test_different_history_does_not_supply_label():
    original, v1, v2 = sources()
    original[1]["messages"][2]["content"] = "different history"
    combined, _ = recorded_source_items(original, v1, v2)
    histories, mapping = prepare_histories(v2)
    truth = build_history_truth(v2, histories, mapping, source_items=combined)
    assert coverage_counts(truth)["unknown"] == 1


def test_v2_metadata_and_source_focus_conflicts_fail_closed():
    original, v1, v2 = sources()
    altered = copy.deepcopy(v2)
    altered[0]["operation"] = "mention"
    with pytest.raises(ValueError, match="exact replay"):
        recorded_source_items(original, v1, altered)
    original[1]["setting"]["operation"] = "mention"
    with pytest.raises(ValueError, match="focus metadata conflict"):
        recorded_source_items(original, v1, v2)


def test_same_history_with_different_event_positions_is_rejected():
    original, v1, v2 = sources()
    original[1]["event_positions"][1]["setting_message_index"] = 5
    with pytest.raises(ValueError, match="event positions differ"):
        recorded_source_items(original, v1, v2)


def test_inconsistent_placeholder_observations_remain_unknown():
    original, v1, _ = sources()
    third = copy.deepcopy(original[0])
    third["item_id"] = "third"
    original.append(third)
    saved = copy.deepcopy(third)
    saved["messages"][5]["content"] = "another generated change"
    v1.append(saved)
    v2, _ = build_dev_v2(v1)
    combined, summary = recorded_source_items(original, v1, v2)
    histories, mapping = prepare_histories(v2)
    truth = build_history_truth(v2, histories, mapping, source_items=combined)
    assert summary["placeholder_conflicts"] == 1
    assert summary["extra_recorded_labels"] == 0
    assert coverage_counts(truth)["unknown"] == 2
