from scripts import reset_dev3_given_run as run


def test_eligible_items_isolates_failed_positions(monkeypatch):
    monkeypatch.setattr(run, "p7_design_valid", lambda item: item["item_id"] != "bad-design")
    monkeypatch.setattr(run, "revision_value_status", lambda item: "different")

    def preflight(items, tokenizer, prepare):
        if items[0]["item_id"] == "bad-position":
            raise ValueError("bad position")

    monkeypatch.setattr(run.p13, "preflight", preflight)
    monkeypatch.setattr(run.p7, "preflight_positions", lambda *args: 1)
    items = [{"item_id": "good", "operation": "revise"},
             {"item_id": "bad-design", "operation": "revoke"},
             {"item_id": "bad-position", "operation": "revise"},
             {"item_id": "keep", "operation": "keep"}]
    selected, rejected = run.eligible_items(items, None, None)
    assert [item["item_id"] for item in selected] == ["good"]
    assert rejected == {"design_or_position_preflight": 2}
