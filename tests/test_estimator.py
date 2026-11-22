from seahaze.checks import estimator_toy_check


def test_directional_estimator_toy_gate():
    results = estimator_toy_check()
    failures = [result for result in results if not result.passed]
    assert not failures, failures
