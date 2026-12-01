from __future__ import annotations

from scripts.s24_combine import _paired_revise


def _row(base, item, group, condition, correct):
    return {
        "base_id": base,
        "item_id": item,
        "group": group,
        "condition": condition,
        "checks": {"correct": correct},
    }


def test_paired_revise_uses_per_question_values_and_ignores_other_groups():
    rows = [
        _row("b1", "b1-q1", "revise", "left", True),
        _row("b1", "b1-q1", "revise", "right", False),
        _row("b1", "b1-q2", "revise", "left", False),
        _row("b1", "b1-q2", "revise", "right", False),
        _row("b2", "b2-q1", "revise", "left", True),
        _row("b2", "b2-q1", "revise", "right", True),
        _row("b2", "b2-q2", "revise", "left", True),
        _row("b2", "b2-q2", "revise", "right", True),
        _row("b3", "b3-q1", "revoke", "left", True),
        _row("b3", "b3-q1", "revoke", "right", False),
    ]

    result = _paired_revise(rows, "left", "right")

    assert result["mean"] == 0.25
    assert result["bases"] == 2
    assert result["items"] == 4
