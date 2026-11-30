from __future__ import annotations

import torch

from scripts import s21_core


def _attention_and_logits():
    logits = torch.tensor([[[[4.0, 1.0, 2.0, 0.0, 3.0]]]])
    return torch.softmax(logits, dim=-1), logits


def test_apply_routes_moves_exact_mass_and_preserves_other_tokens():
    att, logits = _attention_and_logits()
    routed = s21_core.apply_routes(att, logits, [([1], [3, 4])])
    assert torch.allclose(routed.sum(dim=-1), torch.ones_like(routed), atol=1e-5)
    assert routed[..., 1].item() == 0.0
    assert torch.allclose(routed[..., [0, 2]], att[..., [0, 2]])
    assert torch.allclose(
        routed[..., [3, 4]].sum(),
        routed[..., [3, 4]].sum(),
    )
    assert torch.allclose(
        routed[..., [3, 4]].sum() - att[..., [3, 4]].sum(),
        att[..., 1].sum(),
        atol=1e-5,
    )


def test_apply_routes_zero_old_mass_is_identity():
    att, logits = _attention_and_logits()
    att[..., 1] = 0.0
    att = att / att.sum(dim=-1, keepdim=True)
    routed = s21_core.apply_routes(att, logits, [([1], [2, 3])])
    assert torch.allclose(routed, att, atol=1e-5)


def test_apply_routes_two_edges_to_same_update_add_both_masses():
    att, logits = _attention_and_logits()
    routed = s21_core.apply_routes(att, logits, [([1], [3, 4]), ([2], [3, 4])])
    assert routed[..., 1].item() == 0.0
    assert routed[..., 2].item() == 0.0
    assert torch.allclose(
        routed[..., [3, 4]].sum() - att[..., [3, 4]].sum(),
        att[..., 1].sum() + att[..., 2].sum(),
        atol=1e-5,
    )


def test_apply_routes_and_adapt_support_real_attention_rank():
    logits = torch.randn(2, 3, 4, 5)
    att = torch.softmax(logits, dim=-1)

    routed = s21_core.apply_routes(att, logits, [([1], [3, 4])])
    assert routed.shape == att.shape
    assert torch.allclose(routed.sum(dim=-1), torch.ones_like(routed[..., 0]), atol=1e-5)
    assert torch.all(routed[..., 1] == 0)

    adapted = s21_core.apply_adapt(
        logits,
        {"C": [3, 4], "O": [1, 2], "m": 1.0, "cap": 8.0, "last_only": False},
    )
    assert adapted.shape == logits.shape


def test_apply_adapt_reaches_target_ratio_and_respects_already_good():
    logits = torch.tensor([[[[2.0, 1.0, 0.0, -1.0]]]])
    adapt = {"C": [2], "O": [0], "m": 1.0, "cap": 8.0, "last_only": False}
    changed = s21_core.apply_adapt(logits, adapt)
    ratio = changed[..., 2] - changed[..., 0]
    assert torch.isclose(ratio, torch.tensor(1.0), atol=1e-5)
    already = logits.clone()
    already[..., 2] = 3.0
    result = s21_core.apply_adapt(
        already,
        {"C": [2], "O": [0], "m": 1.0, "cap": 8.0, "last_only": False},
    )
    assert torch.allclose(result, already)


def test_apply_adapt_last_only_changes_only_last_query():
    logits = torch.zeros(1, 1, 3, 4)
    result = s21_core.apply_adapt(
        logits,
        {"C": [2], "O": [0], "m": 2.0, "cap": 8.0, "last_only": True},
    )
    assert torch.equal(result[..., :-1, :], logits[..., :-1, :])
    assert not torch.equal(result[..., -1:, :], logits[..., -1:, :])


def test_resolve_routes_follows_update_chain():
    edges = [("t", "u1"), ("u1", "u2"), ("u2", "u3")]
    old_tokens = {"t": [1, 2], "u1": [3], "u2": [4]}
    message_tokens = {"u1": [3], "u2": [4], "u3": [5, 6]}
    order = {"t": 0, "u1": 1, "u2": 2, "u3": 3}

    routes = s21_core.resolve_routes(edges, old_tokens, message_tokens, order)

    assert routes == [([1, 2], [5, 6]), ([3], [5, 6]), ([4], [5, 6])]


def test_resolve_routes_uses_latest_direct_update():
    routes = s21_core.resolve_routes(
        [("t", "u1"), ("t", "u2")],
        {"t": [1]},
        {"u1": [2], "u2": [3]},
        {"t": 0, "u1": 1, "u2": 2},
    )

    assert routes == [([1], [3])]
