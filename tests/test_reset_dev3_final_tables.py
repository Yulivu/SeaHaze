import pytest

from scripts.reset_dev3_final_tables import aggregate, detector_annotated_counts, render_markdown
from scripts.reset_dev3_given_backend import CONDITIONS
from seahaze.reset.p13_detector import Detector, Request


def test_complete_paired_tables_and_unparseable_votes():
    rows = []
    for item in ("one", "two"):
        for condition in CONDITIONS:
            correct = condition == "v4-given" or item == "one"
            rows.append({"item_id": item, "base_id": item, "condition": condition,
                         "gated_correct": correct, "invalid": False, "recurrence": False,
                         "repeat_degenerate": False, "both_relevant": None if item == "one" else True,
                         "qwen_yes": True, "gemma_yes": None if item == "one" else True,
                         "generated_tokens": 70, "scored_tokens": 64})
    table = aggregate(rows, draws=50)
    assert table["v4-given"]["correct"] == 2
    assert table["none"]["minus_v4-given"]["mean"] == -0.5
    assert table["none"]["relevance_unknown"] == 1
    with pytest.raises(ValueError):
        aggregate(rows[:-1], draws=50)


def test_detector_does_not_label_unannotated_messages_as_false():
    events = [{"setting_id": "a", "setting_message_index": 1, "update_message_index": 3, "operation": "revise"},
              {"setting_id": "b", "setting_message_index": 5, "update_message_index": 7, "operation": "mention"}]
    items = [{"item_id": "i", "setting": {"setting_id": "a"}, "operation": "revise", "truth_events": events},
             {"item_id": "j", "setting": {"setting_id": "b"}, "operation": "mention", "truth_events": events}]
    states = [Detector(requests=[Request(1, "a"), Request(9, "b")], links=[
        {"setting_message_index": 1, "update_message_index": 3, "p": 0.8},
        {"setting_message_index": 1, "update_message_index": 7, "p": 0.6},
        {"setting_message_index": 9, "update_message_index": 11, "p": 0.4},
    ])]
    result = detector_annotated_counts(items, {"i": "h1", "j": "h1"}, [{"history_id": "h1"}], states)
    assert result["annotated_settings"] == 2
    assert result["settings_recalled"] == 1
    assert result["correct_changed_links"] == 1
    assert result["links_at_annotated_mentions"] == 1
    assert "links_at_unlabeled_messages" not in result
    filtered = detector_annotated_counts(items[:1], {"i": "h1"}, [{"history_id": "h1"}], states)
    assert filtered["annotated_settings"] == 1
    assert filtered["links_at_annotated_mentions"] == 0


def test_report_marks_unlabeled_messages_unknown():
    result = {"tables": {}, "screen": {"items": 2, "excluded": 1, "retained": 1, "groups": {}},
              "eight_before": 1, "eight_retained": 1, "none_latest": {"conditions": {}},
              "detector": {"focus_counts": {"all": {"changed_total": 1}}},
              "detector_annotated_histories": {"settings_recalled": 1, "annotated_settings": 1,
                  "correct_changed_links": 1, "annotated_changed_links": 1,
                  "wrong_links_at_annotated_changes": 0, "links_at_annotated_mentions": 0,
                  "p_distribution": {}}}
    text = render_markdown(result)
    assert "只统计保留题对应的标注事件" in text
    assert "精确率和普通消息误连接率未知" in text
