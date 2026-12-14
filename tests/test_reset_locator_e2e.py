from scripts.reset_locator_e2e import plan, run


def test_keep_items_run_none_only_and_changed_run_methods():
    items = [{"item_id": "k", "operation": "keep"}, {"item_id": "r", "operation": "revise"}]
    rows = plan(items)
    assert rows[0]["conditions"] == ["none"]
    assert rows[1]["conditions"] == ["none", "v4-selected", "CICM-selected"]


def test_end_to_end_locates_every_item_even_keep():
    rows = plan([{"item_id": "k", "operation": "keep"}])
    seen = []
    out = run(rows, locate=lambda row: "PAIR",
              generate=lambda row, cond, pair: (seen.append((cond, pair)) or "ok"),
              score=lambda reply: {"valid": bool(reply)})
    assert seen == [("none", "PAIR")]
    assert out[0]["valid"] is True


def test_switch_kind_uses_closed_question_not_gold():
    from scripts.reset_locator_e2e import SWITCH_KIND_PROMPT, switch_kind
    assert SWITCH_KIND_PROMPT.endswith("Reply with one word: CANCEL, REPLACE or UNKNOWN.")
    row = {"rule": "Use lowercase.", "update": "Use capitals."}
    assert switch_kind(row, lambda prompt: "CANCEL") == "revoke"
    assert switch_kind(row, lambda prompt: "REPLACE") == "replace"
    assert switch_kind(row, lambda prompt: "UNKNOWN") is None
    assert switch_kind(row, lambda prompt: True) is None
    assert switch_kind(None, lambda prompt: "CANCEL") is None
