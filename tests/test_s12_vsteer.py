from scripts.s12_vsteer import _selected_heads


def test_selected_heads_keeps_only_positive_mean_delta():
    stats = [
        {"layer": 1, "head": 0, "mean_delta": 0.2},
        {"layer": 1, "head": 1, "mean_delta": 0.0},
        {"layer": 2, "head": 3, "mean_delta": -0.1},
        {"layer": 2, "head": 4, "mean_delta": 0.5},
    ]

    assert _selected_heads(stats) == {1: [0], 2: [4]}
