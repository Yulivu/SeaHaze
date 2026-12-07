from types import SimpleNamespace

from scripts.s12_vsteer import _decoder_layers, _selected_heads


def test_selected_heads_keeps_only_positive_mean_delta():
    stats = [
        {"layer": 1, "head": 0, "mean_delta": 0.2},
        {"layer": 1, "head": 1, "mean_delta": 0.0},
        {"layer": 2, "head": 3, "mean_delta": -0.1},
        {"layer": 2, "head": 4, "mean_delta": 0.5},
    ]

    assert _selected_heads(stats) == {1: [0], 2: [4]}


def test_selected_heads_maps_query_groups_to_kv_heads():
    stats = [
        {"layer": 1, "head": 7, "mean_delta": 0.2},
        {"layer": 1, "head": 8, "mean_delta": 0.1},
        {"layer": 1, "head": 9, "mean_delta": 0.3},
    ]

    assert _selected_heads(stats, n_q=24, n_kv=4) == {1: [1]}


def test_decoder_layers_handles_nested_language_model():
    layers = [object()]
    model = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(layers=layers),
        )
    )

    assert _decoder_layers(model) is layers
