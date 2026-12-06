from __future__ import annotations

from seahaze.reset.api import APIResult
from seahaze.reset.runner import expand_behavior_jobs, result_row


def test_expand_behavior_jobs_none_and_latest():
    item = {
        "item_id": "i1",
        "base_id": "b1",
        "messages": [{"role": "user", "content": "Hello"}],
        "reset_type": "T1",
        "operation": "keep",
    }
    jobs = expand_behavior_jobs([item])
    assert [job["condition"] for job in jobs] == ["none", "latest"]
    assert jobs[0]["messages"] == item["messages"]
    assert jobs[1]["messages"][0]["role"] == "system"


def test_result_row_classifies_empty():
    job = {"item_id": "i1"}
    row = result_row(job, APIResult("", 3, 0))
    assert row["status"] == "empty"
    assert row["response_text_private"] == ""
