from __future__ import annotations

from scripts.s22_new_natural_generate import _failure_counts


def test_failure_counts_separates_invalid_and_ack_failures():
    rows = {
        "a": {
            "retained": True,
            "attempts": [{"valid": True}],
        },
        "b": {
            "retained": False,
            "attempts": [{"valid": False}, {"valid": False}],
        },
        "c": {
            "retained": False,
            "attempts": [{"valid": True}],
        },
    }
    assert _failure_counts(rows) == {
        "retained": 1,
        "semantic_rejected": 1,
        "validation_or_acknowledgement_failed": 1,
    }
