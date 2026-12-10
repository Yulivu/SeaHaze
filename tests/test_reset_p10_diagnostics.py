from __future__ import annotations

import pytest
import torch

from scripts.reset_p10_diagnostic import (
    _restore_cache_after_suffix,
    _snapshot_linear_cache,
)
from seahaze.reset.version_flow import (
    excess_attention,
    excess_vector,
    quantiles,
    recall_by,
    select_edge,
    sigmoid,
)


def test_excess_attention_uses_other_later_messages_as_median_control():
    attention = {
        1: {},
        3: {1: 0.2},
        5: {1: 0.5},
        7: {1: 0.4},
    }
    assert excess_attention(attention, 5, 1, [1, 3, 5, 7]) == pytest.approx(0.2)
    vector = excess_vector(attention, 5, [1, 3, 5, 7])
    assert vector[1] == pytest.approx(0.2)
    assert vector[3] == 0.0


def test_select_edge_returns_none_for_zero_mass_and_uses_low_index_tie_break():
    assert select_edge({1: 0.0, 3: 0.0}) == (None, 0.0, 0.0)
    target, confidence, total = select_edge({3: 0.4, 1: 0.4, 7: 0.2})
    assert target == 1
    assert confidence == 0.4
    assert total == 1.0


def test_sigmoid_and_quantiles_are_stable():
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0
    values = quantiles(range(11))
    assert values["n"] == 11
    assert values["p10"] == 1.0
    assert values["p50"] == 5.0
    assert values["p90"] == 9.0


def test_recall_helpers_aggregate_and_slice():
    rows = [
        {"truth_target": 1, "raw": 1, "type": "T1"},
        {"truth_target": 3, "raw": 3, "type": "T1"},
        {"truth_target": 5, "raw": 1, "type": "T2"},
    ]
    assert recall_by(rows, "raw") == {"n": 3, "matched": 2, "recall": 2 / 3}
    by_type = recall_by(rows, "raw", "type")
    assert by_type["T1"]["recall"] == 1.0
    assert by_type["T2"]["recall"] == 0.0


class _DynamicLayer:
    def __init__(self) -> None:
        self.keys = torch.arange(6).reshape(1, 1, 3, 2)
        self.values = torch.arange(6).reshape(1, 1, 3, 2)

    def crop(self, tokens_to_remove: int) -> None:
        remove = abs(tokens_to_remove)
        self.keys = self.keys[:, :, :-remove]
        self.values = self.values[:, :, :-remove]


class _LinearLayer:
    def __init__(self) -> None:
        self.conv_states = torch.ones(1, 2)
        self.recurrent_states = torch.ones(1, 3)
        self.has_previous_state = True


class _Cache:
    def __init__(self) -> None:
        self.layers = [_LinearLayer(), _DynamicLayer()]


def test_hybrid_cache_rollback_restores_linear_and_crops_dynamic():
    cache = _Cache()
    snapshot = _snapshot_linear_cache(cache)
    cache.layers[0].conv_states.add_(5)
    cache.layers[0].recurrent_states.mul_(3)
    cache.layers[1].keys = torch.cat(
        [cache.layers[1].keys, torch.zeros(1, 1, 1, 2)],
        dim=2,
    )
    _restore_cache_after_suffix(cache, snapshot, 1)
    assert torch.equal(cache.layers[0].conv_states, torch.ones(1, 2))
    assert torch.equal(cache.layers[0].recurrent_states, torch.ones(1, 3))
    assert cache.layers[1].keys.shape[2] == 3
