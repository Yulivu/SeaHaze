import torch

from scripts.reset_p8_cross_family import _fallback_heads, _selected_heads_for_structure
from scripts.s31_version import version_sub


def test_version_sub_infinite_ratio_g1_moves_all_old_mass_to_new() -> None:
    attention = torch.tensor([[[[0.4, 0.1, 0.3, 0.2]]]], dtype=torch.float32)
    links = [
        {
            "old": torch.tensor([0]),
            "new": torch.tensor([1]),
            "r": float("inf"),
        }
    ]
    output = version_sub(attention, links, r=float("inf"), g=1.0)
    expected = torch.tensor([[[[0.0, 0.5, 0.3, 0.2]]]], dtype=torch.float32)
    assert torch.allclose(output, expected, atol=1e-6)


def test_version_sub_without_links_is_identity() -> None:
    attention = torch.rand(2, 3, 4, 5)
    assert torch.equal(version_sub(attention, [], r=float("inf"), g=1.0), attention)


def test_fallback_heads_uses_per_layer_kv_counts() -> None:
    structure = {
        "num_key_value_heads": 8,
        "full_attention_layers_zero_based": [0, 1],
        "full_layer_num_key_value_heads": {0: 4, 1: 8},
    }
    assert _fallback_heads(structure) == {
        0: [0, 1, 2, 3],
        1: list(range(8)),
    }


def test_selected_heads_map_query_heads_to_per_layer_kv_heads() -> None:
    structure = {
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "full_layer_num_key_value_heads": {5: 4, 6: 8},
    }
    stats = [
        {"layer": 5, "head": 9, "mean_delta": 1.0},
        {"layer": 5, "head": 31, "mean_delta": 1.0},
        {"layer": 6, "head": 9, "mean_delta": 1.0},
    ]
    assert _selected_heads_for_structure(stats, structure) == {
        5: [1, 3],
        6: [2],
    }
