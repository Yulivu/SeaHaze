import math

from scripts.reset_s11_ablation import CONDITIONS


def test_s11_condition_grid_matches_p1_settings():
    assert CONDITIONS["r-e2-g16"]["r"] == math.e**2
    assert CONDITIONS["r-e4-g16"]["r"] == math.e**4
    assert math.isinf(CONDITIONS["r-inf-g16"]["r"])
    assert {CONDITIONS[name]["g"] for name in ("r-e4-g1", "r-e4-g4", "r-e4-g16")} == {
        1,
        4,
        16,
    }
    assert CONDITIONS["r-e4-g16"]["protected"] is True
    assert CONDITIONS["r-e4-g16-unprotected"]["protected"] is False
