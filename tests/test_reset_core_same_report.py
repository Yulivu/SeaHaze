import pytest

from scripts import reset_core_same_report as report


def item(name, operation, old, new):
    return {"item_id": name, "base_id": name, "reset_type": "T2", "operation": operation,
            "setting": {"old_value": old, "new_value": new},
            "messages": [{"role": "system", "content": "synthetic"}]}


def test_recovery_checks_coverage_and_saved_gate(monkeypatch):
    items = [item("a", "revise", "old", "new"), item("b", "revise", "same", "same"),
             item("c", "keep", "old", "old"), item("d", "revise", "old", None)]
    selected = report.selected_items(items)
    assert set(selected) == {"a", "c"}
    responses = [{"item_id": key, "condition": condition} for key in selected for condition in report.CONDITIONS]
    saved = [{**row, "valid": True, "raw_correct": True, "gated_correct": True} for row in responses]
    monkeypatch.setattr(report, "_score", lambda item, row, clues: {**row, "valid": True,
                        "raw_correct": True, "gated_correct": True})
    assert len(report.recover(selected, responses, saved, [])) == 4
    with pytest.raises(ValueError, match="coverage"):
        report.recover(selected, responses[:-1], saved, [])
    saved[0]["valid"] = False
    with pytest.raises(ValueError, match="disagrees"):
        report.recover(selected, responses, saved, [])
