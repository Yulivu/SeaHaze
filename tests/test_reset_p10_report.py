import pytest

from scripts.reset_p10_diagnostic_report import _ordinary_w_sum


def test_ordinary_weight_uses_excess_confidence():
    attention = {
        1: {},
        3: {1: 0.3},
        5: {1: 0.6, 3: 0.3},
        7: {1: 0.5, 3: 0.1, 5: 0.1},
    }
    assert _ordinary_w_sum(
        attention, {1: 0.9, 5: 0.8}, [1, 5], [1, 3, 5, 7]
    ) == pytest.approx(0.4)
