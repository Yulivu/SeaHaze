from seahaze.checks import (
    estimator_equivalence_check,
    estimator_toy_check,
    independent_singleton_check,
)


def test_directional_estimator_toy_gate():
    results = estimator_toy_check()
    failures = [result for result in results if not result.passed]
    assert not failures, failures


def test_directional_no_prior_equivalence():
    results = estimator_equivalence_check()
    assert all(result.passed for result in results), results


def test_independent_add_singleton_identity():
    result = independent_singleton_check()
    assert result.passed, result
