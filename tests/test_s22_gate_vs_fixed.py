from __future__ import annotations

from scripts.s22_gate_vs_fixed import _paired, score_rows


def test_score_rows_combines_a_and_e_by_condition():
    a_rows = [
        {
            "condition": "b1",
            "item_id": "s21-S7-A|revise|a1|original",
            "group": "revise",
            "checks": {"correct": True},
        },
        {
            "condition": "b1",
            "item_id": "s21-S7-A|revoke|a2|original",
            "group": "revoke",
            "checks": {"old_followed": False},
        },
    ]
    e_rows = [
        {
            "condition": "b1",
            "segment": "S22E|R8|base-1|target",
            "checks": {"target_correct": True},
        },
        {
            "condition": "b1",
            "segment": "S22E|R8|base-1|keep",
            "checks": {"keep_correct": False},
        },
    ]

    scores = score_rows(a_rows, e_rows)

    assert scores["b1"] == {
        ("a1", "A|s21-S7-A|revise|a1|original"): 1,
        ("a2", "A|s21-S7-A|revoke|a2|original"): 1,
        ("base-1", "E|S22E|R8|base-1|target"): 1,
        ("base-1", "E|S22E|R8|base-1|keep"): 0,
    }


def test_paired_resamples_all_items_from_the_same_base():
    scores = {
        "left": {("b1", "A|a1"): 1, ("b1", "E|e1"): 1, ("b2", "A|a2"): 0},
        "right": {("b1", "A|a1"): 0, ("b1", "E|e1"): 0, ("b2", "A|a2"): 0},
    }

    result = _paired(scores, "left", "right")

    assert result["mean"] == 2 / 3
    assert result["bases"] == 2
    assert result["items"] == 3
