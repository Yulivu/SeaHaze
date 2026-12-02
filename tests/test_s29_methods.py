from __future__ import annotations

import torch

from scripts import s29_methods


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
