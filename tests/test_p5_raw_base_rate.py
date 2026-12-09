from scripts.reset_p5_raw_base_rate import _original_items


def test_original_items_maps_v1_and_filters_design() -> None:
    core = [
        {
            "item_id": "core-keep",
            "v1_item_id": "v1-keep",
            "reset_type": "T3",
            "operation": "keep",
            "history_id": "h1",
            "setting": {"setting_id": "s"},
        },
        {
            "item_id": "core-invalid",
            "v1_item_id": "v1-invalid",
            "reset_type": "T7",
            "operation": "revoke",
            "history_id": "h2",
            "setting": {"setting_id": "s"},
        },
    ]
    original = [
        {"item_id": "v1-keep", "messages": []},
        {"item_id": "v1-invalid", "messages": []},
    ]
    rows, report = _original_items(core, original, {"T3", "T7"})
    assert [row["item_id"] for row in rows] == ["v1-keep"]
    assert report["selected_original_items"] == 1
