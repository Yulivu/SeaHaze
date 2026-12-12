from scripts.reset_locator_e2e import plan, run


def test_keep_items_run_none_only_and_changed_run_methods():
    items = [{"item_id": "k", "operation": "keep"}, {"item_id": "r", "operation": "revise"}]
    rows = plan(items)
    assert rows[0]["conditions"] == ["none"]
    assert rows[1]["conditions"] == ["none", "v4-selected", "CICM-selected"]


def test_end_to_end_keeps_no_link_for_keep():
    rows = plan([{"item_id": "k", "operation": "keep"}])
    seen = []
    out = run(rows, locate=lambda row: "PAIR",
              generate=lambda row, cond, pair: (seen.append((cond, pair)) or "ok"),
              score=lambda reply: {"valid": bool(reply)})
    assert seen == [("none", None)]
    assert out[0]["valid"] is True
