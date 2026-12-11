from scripts.reset_same_value_audit import summarize
from seahaze.reset.revision_values import revision_value_status


def test_status_and_counts_do_not_infer_missing_values():
    def item(name, kind, operation, old, new):
        return {"item_id": name, "base_id": name, "reset_type": kind, "operation": operation,
                "setting": {"old_value": old, "new_value": new},
                "messages": [{"role": "system", "content": "synthetic"}]}

    rows = [item("a", "T2", "revise", "Same", "same!"), item("b", "T2", "revise", "old", "new"),
            item("c", "T8", "revise", "old", None), item("d", "T4", "revise", "x", "x"),
            item("e", "T2", "keep", "old", "old")]
    assert revision_value_status(rows[-1]) == "not_applicable"
    summary = summarize(rows)
    assert summary["design_valid_items"] == 4
    assert summary["revision_by_type"]["T2"] == {
        "design_valid_different": 1, "design_valid_same": 1, "different": 1, "same": 1, "total": 2,
    }
    assert summary["revision_by_type"]["T8"]["unknown"] == 1
    assert summary["revision_by_type"]["T4"]["same"] == 1
    assert "design_valid_same" not in summary["revision_by_type"]["T4"]
