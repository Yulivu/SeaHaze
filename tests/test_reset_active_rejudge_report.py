from scripts.reset_active_rejudge import CONDITIONS
from scripts.reset_active_rejudge_report import summarize


def test_summary_distinguishes_old_new_and_paired():
    rows = []
    for condition in CONDITIONS:
        for i in range(3):
            rows.append({"item_id": str(i), "base_id": str(i), "condition": condition,
                         "gated_correct": True, "old_relevant": False, "new_relevant": True,
                         "old_joint": False, "new_joint": True, "qwen": True, "gemma": True})
    result = summarize(rows)
    assert result["v4-given"]["old_joint"] == 0
    assert result["v4-given"]["new_joint"] == 3
    assert result["v4-given"]["new_joint_minus_old"]["mean"] == 1
    assert result["v4-given"]["minus_none"]["mean"] == 0
