from __future__ import annotations

from scripts.s26_new_run import BASE, _queries


def test_new_condition_order_and_queries():
    assert BASE == ("none", "explicit", "edit", "route", "remind-all", "b1")
    record = {
        "target_queries": ["q1", "q2"],
        "keep_query": "keep",
    }
    assert [name for name, _query in _queries(record)] == ["target-1", "target-2", "keep"]
