from types import SimpleNamespace

from scripts.s12_vsteer import _decoder_layers, _selected_heads, _value_mask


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


def test_whole_rule_span_uses_entire_setting_message():
    prepared = {
        "full_ids": list(range(10)),
        "messages": [
            {"role": "user", "content": "system"},
            {"role": "user", "content": "rule"},
            {"role": "user", "content": "probe"},
        ],
        "message_token_spans": [(0, 2), (3, 7), (8, 10)],
        "message_char_spans": [(0, 2), (3, 4), (5, 6)],
        "offsets": [(index, index + 1) for index in range(10)],
    }
    item = {
        "positions": {"setting_message_index": 1},
        "setting": {"old_value": "rule"},
    }

    mask, source = _value_mask(prepared, item, span_mode="whole_rule")

    assert source == "whole_rule_span"
    assert mask.tolist() == [False, False, False, True, True, True, True, False, False, False]
