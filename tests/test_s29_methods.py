from __future__ import annotations

import torch
import torch.nn.functional as functional

from scripts import s16_attention, s29_methods


def test_beta_formula_clamps_to_range():
    values = {
        "current": torch.tensor([10.0, 0.0, -10.0]),
        "old": torch.tensor([8.0, 0.0, 1.0]),
    }
    beta = s29_methods._beta_for_pair(values, 1)
    assert beta.tolist() == [0.0, 0.5, 6.0]


def test_action_span_uses_index_list_endpoints():
    rule = {"action": [5, 6, 7]}
    assert s29_methods._action_span(rule) == (5, 8)


def test_select_prefers_fewer_heads_then_smaller_multiplier():
    none = {
        "keep": {"old_rule_followed": 70, "n": 80},
        "hardneg": {"old_rule_followed": 76, "n": 80},
    }
    base = {
        "keep": {"old_rule_followed": 68, "n": 80},
        "hardneg": {"old_rule_followed": 74, "n": 80},
        "target_total": 120,
    }
    settings = {
        "cicm-k4-m4": dict(base),
        "cicm-k4-m1": dict(base),
    }
    result = s29_methods._select(
        settings,
        none,
        {"cicm-k4-m4": (4, 4), "cicm-k4-m1": (4, 1)},
    )
    assert result["selected"] == "cicm-k4-m1"


def test_last_query_output_matches_manual_last_row_bias():
    torch.manual_seed(0)
    query = torch.randn(1, 2, 4, 3)
    key = torch.randn(1, 2, 4, 3)
    value = torch.randn(1, 2, 4, 3)
    mask = torch.zeros(1, 1, 4, 4)
    head_bias = torch.randn(2, 4)
    scaling = 3**-0.5

    actual = s16_attention._last_query_output(
        query, key, value, mask, head_bias, scaling
    )
    normal = functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        dropout_p=0.0,
        scale=scaling,
        is_causal=False,
    )
    last_scores = (
        query[:, :, -1:, :] @ key.transpose(-1, -2)
    ) * scaling + head_bias.view(1, 2, 1, 4)
    last = torch.softmax(last_scores, dim=-1) @ value

    assert torch.allclose(actual[:, :, :-1], normal[:, :, :-1], atol=1e-6)
    assert torch.allclose(actual[:, :, -1:], last, atol=1e-6)


def test_last_query_output_fast_matches_manual_last_row_bias():
    torch.manual_seed(1)
    query = torch.randn(1, 2, 1, 3)
    key = torch.randn(1, 2, 4, 3)
    value = torch.randn(1, 2, 4, 3)
    mask = torch.zeros(1, 1, 1, 4)
    head_bias = torch.randn(2, 4)
    scaling = 3**-0.5

    actual = s16_attention._last_query_output(
        query, key, value, mask, head_bias, scaling, fast=True
    )
    scores = (query @ key.transpose(-1, -2)) * scaling
    expected = torch.softmax(
        scores + head_bias.view(1, 2, 1, 4), dim=-1
    ) @ value

    assert torch.allclose(actual, expected, atol=1e-6)
