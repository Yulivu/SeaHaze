from __future__ import annotations

import pytest

from seahaze.reset.metrics import (
    binary_auc,
    bootstrap_mean_ci,
    fleiss_kappa,
    invalid_reason_counts,
    paired_by_base,
    pairwise_agreement,
    summarize_rows,
    twin_differences,
)


def test_bootstrap_mean_ci_deterministic():
    first = bootstrap_mean_ci([[0], [1], [1]], draws=100, seed=2)
    second = bootstrap_mean_ci(([0], [1], [1]), draws=100, seed=2)
    assert first == second
    assert first["mean"] == pytest.approx(2 / 3)
    assert first["base_dialogues"] == 3


def test_paired_by_base():
    rows = [
        {"item_id": "i1", "base_id": "b1", "condition": "a", "gated_correct": 1},
        {"item_id": "i1", "base_id": "b1", "condition": "b", "gated_correct": 0},
        {"item_id": "i2", "base_id": "b2", "condition": "a", "gated_correct": 0},
        {"item_id": "i2", "base_id": "b2", "condition": "b", "gated_correct": 0},
    ]
    result = paired_by_base(rows, left_condition="a", right_condition="b", draws=100)
    assert result["mean"] == 0.5
    assert result["items"] == 2


def test_summarize_rows_and_invalid_reasons():
    rows = [
        {"reset_type": "T1", "raw_correct": True, "gated_correct": True, "valid": True, "word_count": 8},
        {
            "reset_type": "T1",
            "raw_correct": True,
            "gated_correct": False,
            "valid": False,
            "invalid_reason": "too_short",
            "word_count": 2,
        },
    ]
    summary = summarize_rows(rows, "reset_type")["T1"]
    assert summary["raw_score"] == 1
    assert summary["gated_score"] == 0.5
    assert summary["invalid_rate"] == 0.5
    assert summary["median_words"] == 5
    assert invalid_reason_counts(rows) == {"too_short": 1}


def test_fleiss_kappa_perfect_and_disagreement():
    assert fleiss_kappa([[1, 1, 1], [0, 0, 0]]) == pytest.approx(1.0)
    assert fleiss_kappa([[1, 0], [0, 1]]) < 0


def test_pairwise_agreement():
    report = pairwise_agreement({"q": {"1": 1, "2": 0}, "g": {"1": 1, "2": 1}})
    assert report["g:q"]["matches"] == 1
    assert report["g:q"]["agreement"] == 0.5


def test_binary_auc_perfect_and_reversed():
    assert binary_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert binary_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)


def test_binary_auc_ties():
    assert binary_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_twin_differences():
    rows = [
        {
            "item_id": "orig",
            "twin_item_id": "twin",
            "base_id": "b",
            "condition": "v4",
            "gated_correct": 0,
            "reset_type": "T1",
            "operation": "revise",
            "ambiguity": "L2",
        },
        {
            "item_id": "twin",
            "base_id": "b",
            "condition": "v4",
            "gated_correct": 1,
            "reset_type": "T1",
            "operation": "revise",
            "ambiguity": "L0",
        },
    ]
    output = twin_differences(rows)
    assert output[0]["twin_difference"] == 1
