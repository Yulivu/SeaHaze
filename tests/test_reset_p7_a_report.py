from scripts.reset_p7_a_report import build_report, score_rows


def test_same_run_pair_and_invalid_exclusion(monkeypatch):
    items = [
        {"item_id": "a", "base_id": "a", "reset_type": "T1", "operation": "keep"},
        {"item_id": "b", "base_id": "b", "reset_type": "T6", "operation": "revise"},
    ]
    pairs = {i: {"rows": [{"condition": c, "item_id": item["item_id"]} for c in ("none", "latest")]}
             for i, item in enumerate(items)}

    def fake_score(item, row, _clues):
        return {**item, "condition": row["condition"], "ambiguity": "L0", "r_count": 1,
                "history_tokens": 8000, "valid": True, "gated_correct": row["condition"] == "latest",
                "raw_correct": row["condition"] == "latest", "old_match": False, "cross_use": False}

    monkeypatch.setattr("scripts.reset_p7_a_report._score", fake_score)
    scored = score_rows(items, pairs, [])
    assert [row["design_valid"] for row in scored] == [1, 1, 0, 0]
    report = build_report(scored, draws=10)
    assert report["all"]["conditions"]["none"]["n"] == 1
    assert report["all"]["latest_minus_none"]["mean"] == 1
    assert "reset_type=T6" not in report
    assert build_report(scored, draws=10, include_invalid=True)["all"]["conditions"]["none"]["n"] == 2
