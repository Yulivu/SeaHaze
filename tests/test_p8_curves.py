from scripts.reset_p8_curves import _distance_bins, _merge_small, _rate


def test_distance_bins_and_small_merge() -> None:
    bins = _distance_bins(list(range(100)), count=5)
    assert len(bins) >= 2
    assert bins[0][0] == 0
    points = [
        {"bin": "0-10", "n": 5, "followed": 1, "rate": 0.2},
        {"bin": "11-20", "n": 25, "followed": 10, "rate": 0.4},
    ]
    merged = _merge_small(points, minimum=20)
    assert len(merged) == 1
    assert merged[0]["n"] == 30
    assert merged[0]["followed"] == 11


def test_rate_requires_valid_and_correct() -> None:
    rows = [
        {"valid": True, "gated_correct": True},
        {"valid": False, "gated_correct": True},
    ]
    assert _rate(rows) == {"n": 2, "followed": 1, "rate": 0.5}
