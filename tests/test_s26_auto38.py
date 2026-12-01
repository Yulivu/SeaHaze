from __future__ import annotations

from scripts.s26_auto38 import _rules


def test_rules_choose_latest_update_for_each_target():
    prepared = {
        "message_token_spans": {
            1: (10, 12),
            3: (20, 22),
            4: (30, 32),
        }
    }
    entries = [
        {"target_index": 1, "update_index": 3, "auto_span": [10, 11]},
        {"target_index": 1, "update_index": 4, "auto_span": [10, 12]},
    ]
    rules = _rules(prepared, entries)
    assert len(rules) == 1
    assert rules[0]["update_index"] == 4
    assert rules[0]["update"] == [30, 31]
