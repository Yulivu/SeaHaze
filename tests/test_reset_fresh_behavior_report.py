from scripts.reset_fresh_behavior_report import aggregate


def test_aggregate_reports_changed_and_keep_without_text():
    items = [{"item_id": "1", "base_id": "a", "operation": "revise", "r_count": 1,
              "setting": {"setting_id": "s", "reset_type": "T2", "operation": "revise", "ambiguity": "L0",
                          "check_kind": "name", "old_value": "friend", "new_value": "guest"}},
             {"item_id": "2", "base_id": "b", "operation": "keep", "r_count": 1,
              "setting": {"setting_id": "s", "reset_type": "T2", "operation": "keep", "ambiguity": "L0",
                          "check_kind": "name", "old_value": "friend"}}]
    pairs = {index: {"item_id": item["item_id"], "rows": [
        {"item_id": item["item_id"], "condition": condition, "status": "ok", "response_text_private": text}
        for condition, text in (("none", "guest" if index == 0 else "friend"),
                                ("latest", "friend" if index == 0 else "guest"))]}
        for index, item in enumerate(items)}
    report = aggregate(items, pairs)
    assert report["none"]["changed_correct"] == 1 and report["none"]["keep_correct"] == 1
    assert report["latest"]["changed_correct"] == 0 and report["latest"]["keep_correct"] == 0
    assert "guest" not in str(report) and "friend" not in str(report)
