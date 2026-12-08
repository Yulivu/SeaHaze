from scripts.reset_p3_d1_k_detect import _detection_metrics


def test_detection_metrics_separates_changed_recall_and_all_precision():
    items = [
        {
            "item_id": "a",
            "reset_type": "T1",
            "operation": "revise",
            "event_positions": [
                {"setting_message_index": 1, "update_message_index": 3},
            ],
        },
        {
            "item_id": "k",
            "reset_type": "T1",
            "operation": "keep",
            "event_positions": [],
        },
    ]
    detected = [
        {
            "item_id": "a",
            "detections_private": [
                {"target_index": 1, "update_index": 3},
            ],
        },
        {
            "item_id": "k",
            "detections_private": [
                {"target_index": 0, "update_index": 2},
            ],
        },
    ]

    report = _detection_metrics(items, detected)

    assert report["exact_pair_recall"] == 1
    assert report["pair_precision"] == 0.5
