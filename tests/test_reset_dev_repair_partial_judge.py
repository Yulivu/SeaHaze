import copy

import pytest

from scripts import reset_dev_repair_partial_judge as runner


def inputs():
    setting = {"operation": "revise", "reset_type": "T2", "ambiguity": "L1", "old_value": "old",
               "new_value": "new"}
    requests = [{"request_id": f"job-{i}", "key_private": ["history", str(i)],
                 "item_private": {"setting": copy.deepcopy(setting)}} for i in range(3)]
    reps = {tuple(request["key_private"]): {"item": {"setting": copy.deepcopy(setting), "reset_type": "T2",
             "operation": "revise", "positions": {"setting_message_index": 0},
             "messages": [{"role": "user", "content": "original instruction"}]}} for request in requests}
    rows = [{(0, 0): {"failure_reason": None, "text_private": "new"},
             (1, 0): {"failure_reason": "old_present", "text_private": "bad"}},
            {(0, 0): {"failure_reason": None, "text_private": "new"}}]
    return requests, reps, rows


def test_selects_only_successes_and_hides_labels_in_prompt():
    requests, reps, rows = inputs()
    jobs = runner.make_jobs(requests, reps, rows, expected=2)
    assert [job["item_id"] for job in jobs] == ["job-0", "job-1"]
    assert all(job["operation"] == "revise" for job in jobs)
    assert all("revise" not in str(job["messages"]) for job in jobs)
    assert all("original instruction" in str(job["messages"]) for job in jobs)


def test_subset_and_focus_are_fail_closed():
    requests, reps, rows = inputs()
    with pytest.raises(ValueError, match="subset"):
        runner.make_jobs(requests, reps, rows, expected=3)
    reps[("history", "0")]["item"]["setting"]["new_value"] = "wrong"
    with pytest.raises(ValueError, match="metadata"):
        runner.make_jobs(requests, reps, rows, expected=2)


def test_duplicate_successes_or_unresolved_original_setting_fail_closed():
    requests, reps, rows = inputs()
    rows[0][0, 1] = {"failure_reason": None, "text_private": "new"}
    with pytest.raises(ValueError, match="not unique"):
        runner.make_jobs(requests, reps, rows, expected=2)
    requests, reps, rows = inputs()
    reps[("history", "0")]["item"]["messages"][0]["content"] = "[[GENERATE_BAD"
    with pytest.raises(ValueError, match="original setting"):
        runner.make_jobs(requests, reps, rows, expected=2)
