import pytest

from scripts.reset_dev_design_report import recover_scores, report
from scripts.reset_p4_report import CONDITIONS


def test_dev_matrix_filter_and_malformed_prefix_are_separate():
    def item(name, kind, operation, old="x", new="y"):
        return {"item_id": name, "base_id": name, "reset_type": kind, "operation": operation,
                "setting": {"old_value": old, "new_value": new},
                "messages": [{"role": "system", "content": "synthetic"}]}
    items = [item("a", "T1", "revise"), item("b", "T4", "revise"),
             item("c", "T6", "revise"), item("d", "T3", "revise", "same", "SAME!")]
    rows = [{"item_id": item["item_id"], "base_id": item["base_id"], "reset_type": item["reset_type"],
             "operation": item["operation"], "condition": condition, "valid": True,
             "gated_correct": item["item_id"] == "a", "raw_correct": item["item_id"] == "a",
             "old_match": False, "cross_use": False}
            for item in items for condition in CONDITIONS]
    result = report(items, rows)
    assert result["design_valid_items"] == 2
    assert result["design_excluded_counts"] == {"T4|revise": 1, "T6|revise": 1}
    assert result["malformed_prefix_revision_items"] == 1
    assert result["tables"]["design_valid"]["all"]["none"]["lva"] == .5
    assert result["tables"]["design_valid"]["all"]["none"]["counts"]["changed_correct"] == 1
    assert result["tables"]["design_valid_without_malformed_prefix"]["all"]["none"]["lva"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        report(items, rows[:-1])


def test_saved_raw_rescore_must_agree_with_existing_gate():
    item = {"item_id": "a", "base_id": "a", "reset_type": "T3", "operation": "revise",
            "ambiguity": "L0", "setting": {"setting_id": "s", "reset_type": "T3", "operation": "revise",
            "ambiguity": "L0", "check_kind": "start", "old_value": "old", "new_value": "new"},
            "messages": [{"role": "system", "content": "synthetic"}]}
    response = {"item_id": "a", "condition": "none", "reply_private": "new reply"}
    stored = {"item_id": "a", "condition": "none", "valid": True, "raw_correct": True, "gated_correct": True}
    assert recover_scores([item], [response], [stored], [])[0]["old_match"] is False
    with pytest.raises(ValueError, match="disagrees"):
        recover_scores([item], [response], [{**stored, "gated_correct": False}], [])


def test_all_same_value_types_and_missing_values_are_excluded():
    def item(name, kind, old, new):
        return {"item_id": name, "base_id": name, "reset_type": kind, "operation": "revise",
                "setting": {"old_value": old, "new_value": new},
                "messages": [{"role": "system", "content": "synthetic"}]}

    items = [item("different", "T1", "x", "y"), item("same", "T2", "X", "x!"),
             item("unknown", "T8", "x", None)]
    rows = [{"item_id": item["item_id"], "base_id": item["base_id"], "reset_type": item["reset_type"],
             "operation": item["operation"], "condition": condition, "valid": True,
             "gated_correct": item["item_id"] == "different", "raw_correct": item["item_id"] == "different",
             "old_match": False, "cross_use": False}
            for item in items for condition in CONDITIONS]
    result = report(items, rows)
    assert result["design_valid_revision_status"] == {"different": 1, "same": 1, "unknown": 1}
    counts = result["tables"]["design_valid_without_same_or_unknown_revision"]["all"]["none"]["counts"]
    assert counts["target_correct"] == counts["target_n"] == 1
