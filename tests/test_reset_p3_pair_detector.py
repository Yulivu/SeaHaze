from scripts.reset_p3_pair_detector import _histories, _metrics


def _item(item_id, operation="revise", truth=((1, 3),)):
    return {
        "item_id": item_id,
        "base_id": "base",
        "reset_type": "T1",
        "operation": operation,
        "ambiguity": "L1",
        "messages": [
            {"role": "user", "content": "rule"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "update"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "probe"},
        ],
        "event_positions": [
            {
                "setting_message_index": target,
                "update_message_index": update,
            }
            for target, update in truth
        ],
    }


def test_histories_deduplicates_identical_item_histories():
    items = [_item("a"), _item("b")]

    histories, by_item = _histories(items)

    assert len(histories) == 1
    assert by_item == {"a": "h00001", "b": "h00001"}


def test_metrics_separates_exact_and_update_only_recall():
    items = [_item("a"), _item("k", operation="keep", truth=())]

    report = _metrics(items, {"a": {(0, 3)}, "k": set()})

    assert report["exact_pair_recall"] == 0
    assert report["update_only_pair_recall"] == 1
    assert report["pair_precision"] == 0
