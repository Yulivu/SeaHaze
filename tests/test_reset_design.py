from seahaze.reset.design import is_valid_type_operation, valid_items


def test_t7_only_allows_keep_and_mention() -> None:
    assert is_valid_type_operation("T7", "keep")
    assert is_valid_type_operation("T7", "mention")
    assert not is_valid_type_operation("T7", "control")
    assert not is_valid_type_operation("T7", "revise")
    assert not is_valid_type_operation("T7", "revoke")


def test_control_is_only_allowed_for_t1() -> None:
    assert is_valid_type_operation("T1", "control")
    for reset_type in ("T2", "T3", "T4", "T5", "T6", "T8"):
        assert not is_valid_type_operation(reset_type, "control")


def test_valid_items_filters_invalid_cells() -> None:
    items = [
        {"reset_type": "T1", "operation": "control"},
        {"reset_type": "T2", "operation": "control"},
        {"reset_type": "T7", "operation": "revoke"},
        {"reset_type": "T8", "operation": "revise"},
    ]
    assert valid_items(items) == [
        {"reset_type": "T1", "operation": "control"},
        {"reset_type": "T8", "operation": "revise"},
    ]
