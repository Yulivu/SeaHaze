from scripts.reset_p5_b_report import CONDITIONS, _complete_item_ids


def test_complete_item_ids_requires_every_condition() -> None:
    items = [{"item_id": "complete"}, {"item_id": "partial"}]
    responses = [
        {"item_id": "complete", "condition": condition}
        for condition in CONDITIONS
    ]
    responses.extend(
        {"item_id": "partial", "condition": condition}
        for condition in CONDITIONS[:-1]
    )
    assert _complete_item_ids(items, responses) == {"complete"}
