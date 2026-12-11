from copy import deepcopy

from scripts.reset_fresh_full_accept import replies_valid, to_item


def row():
    event = {"setting_id": "s0", "reset_type": "T3", "operation": "revise", "ambiguity": "L1",
             "old_value": "Hello", "new_value": "Welcome", "probe": "Next?"}
    pos = {"setting_id": "s0", "setting_message_index": 1, "update_message_index": 5}
    return {"events": [event], "assignment": {"pilot_index": 60, "event_seed": 42,
            "source_id": "pippa|000001", "r_count": 1}, "assembled": {
        "messages": [{"role": "system", "content": "Persona"},
                     {"role": "user", "content": "setting"}, {"role": "assistant", "content": "ack"},
                     {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there"},
                     {"role": "user", "content": "update"}, {"role": "assistant", "content": "ack"},
                     {"role": "user", "content": "Hi again"}, {"role": "assistant", "content": "Welcome back"},
                     {"role": "user", "content": "Next?"}],
        "source_message_indices": [0, 3, 4, 7, 8], "event_positions": [pos],
        "truth_events": [{**pos, "operation": "revise"}], "probe_message_index": 9}}


def test_checks_old_new_and_truth_positions():
    candidate = row()
    assert replies_valid(candidate)
    bad = deepcopy(candidate)
    bad["assembled"]["messages"][8]["content"] = "Hello back"
    assert not replies_valid(bad)
    bad = deepcopy(candidate)
    bad["assembled"]["truth_events"][0]["update_message_index"] = 3
    assert not replies_valid(bad)
    item = to_item(candidate)
    assert item["positions"]["update_message_index"] == 5 and item["target_unique"] is None


def test_t6_combined_prefix_cannot_exceed_word_limit():
    candidate = row()
    candidate["events"][0].update({"reset_type": "T6", "operation": "keep", "old_value": "2"})
    candidate["assembled"]["event_positions"][0]["update_message_index"] = None
    candidate["assembled"]["truth_events"][0].update({"operation": "keep", "update_message_index": None})
    assert replies_valid(candidate)
    candidate["assembled"]["messages"][8]["content"] = "One two three"
    assert not replies_valid(candidate)
