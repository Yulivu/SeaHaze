import pytest

from scripts.s10_analyze_u import boot_fold_mean


def test_fold_mean_is_not_pooled_when_folds_have_unequal_sizes():
    groups = {"a1": [1, 1, 1], "a2": [1, 1, 1], "b1": [0, 0, 0]}
    assignment = {"a1": "a", "a2": "a", "b1": "b"}
    result = boot_fold_mean(groups, assignment)
    assert result["fold_means"] == {"a": 1.0, "b": 0.0}
    assert result["mean"] == 0.5
    assert result["pooled_mean"] == pytest.approx(2 / 3)
    assert result["n_groups"] == 3
    assert result["n_points"] == 9
    assert result["low"] == result["high"] == 0.5


def test_fold_paired_difference_uses_same_base_samples():
    left = {"a1": [1, 0], "a2": [1, 1], "b1": [0, 1]}
    assignment = {"a1": "a", "a2": "a", "b1": "b"}
    result = boot_fold_mean(left, assignment, left)
    assert result["mean"] == result["low"] == result["high"] == 0.0
    assert result["n_left"] == result["n_right"] == 6


def test_fold_mean_fails_closed_on_missing_fold():
    with pytest.raises(ValueError, match="each fold"):
        boot_fold_mean({"a1": [0]}, {"a1": "a"})


def test_fold_mean_fails_closed_on_missing_assignment():
    with pytest.raises(ValueError, match="missing fold assignment"):
        boot_fold_mean({"a1": [0]}, {})


def test_fold_paired_difference_fails_closed_on_unmatched_bases_or_points():
    assignment = {"a1": "a", "b1": "b"}
    with pytest.raises(ValueError, match="paired groups"):
        boot_fold_mean({"a1": [0], "b1": [1]}, assignment, {"a1": [0]})
    with pytest.raises(ValueError, match="paired groups"):
        boot_fold_mean({"a1": [0], "b1": [1]}, assignment, {"a1": [0], "b1": [1, 0]})
