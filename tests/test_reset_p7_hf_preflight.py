import pytest

from scripts.reset_p7_hf_preflight import preflight
from seahaze.reset.hf_p7_preflight import validate_detection_spans


def history():
    return {"messages": [{"role": "system"}, {"role": "user"}, {"role": "assistant"},
                         {"role": "user"}, {"role": "assistant"}, {"role": "user"}],
            "message_token_spans": [(0, 2), (3, 10), (11, 14), (15, 20), (21, 23), (24, 28)]}


def entry(**changes):
    return {"target_index": 1, "update_index": 3, "auto_span": [4, 8], **changes}


def test_saved_detection_span_must_belong_to_its_original_user_message():
    validate_detection_spans(history(), [entry()])
    validate_detection_spans(history(), [])
    with pytest.raises(ValueError, match="outside_target"):
        validate_detection_spans(history(), [entry(auto_span=[4, 11])])
    with pytest.raises(ValueError, match="indices"):
        validate_detection_spans(history(), [entry(target_index=3, update_index=1)])
    with pytest.raises(ValueError, match="roles"):
        validate_detection_spans(history(), [entry(target_index=2)])
    with pytest.raises(ValueError, match="action"):
        validate_detection_spans(history(), [entry(auto_span=[True, 8])])


def test_preflight_checks_coverage_and_counts_without_exposing_text():
    item = {"item_id": "private-id", "messages": history()["messages"]}
    rows = [{"item_id": "private-id", "detections_private": [entry()]}]
    def prepare(*args, **kwargs):
        return history()

    report = preflight([item], rows, None, prepare)
    assert report["pass"] and report["detections"] == 1
    rows[0]["detections_private"][0]["auto_span"] = [4, 11]
    report = preflight([item], rows, None, prepare)
    assert not report["pass"] and report["failure_categories"] == {"detection_span_outside_target": 1}
    assert "private-id" not in str(report)
    with pytest.raises(ValueError, match="coverage"):
        preflight([item], [], None, prepare)
