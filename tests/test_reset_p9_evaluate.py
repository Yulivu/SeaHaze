from __future__ import annotations

from scripts.reset_p9_evaluate import _saved_pair_predictions
from seahaze.reset.p9_data import HistoryRecord, SettingEvent


def _history() -> HistoryRecord:
    messages = tuple(
        {"role": "user" if index else "system", "content": f"message {index}"}
        for index in range(5)
    )
    return HistoryRecord(
        history_id="h1",
        base_id="base",
        messages=messages,
        user_indices=(1, 2, 3, 4),
        setting_indices=(1,),
        events=(SettingEvent("s1", "T1", "revoke", "L0", 1, 3),),
        item_ids=("i1", "i2"),
    )


def test_saved_pair_predictions_maps_items_and_flags_inconsistent_histories() -> None:
    predictions, report = _saved_pair_predictions(
        [_history()],
        [
            {"item_id": "i1", "pairs_private": [(1, 3)]},
            {"item_id": "i2", "pairs_private": [(1, 4)]},
            {"item_id": "unknown", "pairs_private": [(1, 2)]},
        ],
        key="pairs_private",
    )
    assert predictions == {"h1": {(1, 3), (1, 4)}}
    assert report["unknown_rows"] == 1
    assert report["inconsistent_histories"] == 1


def test_saved_pair_predictions_accepts_d1_detection_objects() -> None:
    predictions, _report = _saved_pair_predictions(
        [_history()],
        [
            {
                "item_id": "i1",
                "detections_private": [
                    {"target_index": 1, "update_index": 3},
                ],
            }
        ],
        key="detections_private",
    )
    assert predictions == {"h1": {(1, 3)}}
