from __future__ import annotations

import torch

from scripts import s21_link_core as link


def _attention():
    logits = torch.tensor([[[[4.0, 1.0, 2.0, 0.0, 3.0]]]])
    return torch.softmax(logits, -1), logits


def test_link_moves_mass_and_normalizes():
    att, logits = _attention()
    result = link.apply_links(
        att,
        logits,
        [{"move": [1], "copy": [], "new": [3, 4], "g": 1.0}],
    )
    assert torch.allclose(result.sum(-1), torch.ones_like(result[..., 0]))
    assert result[..., 1].item() == 0.0
    assert torch.allclose(result[..., [0, 2]], att[..., [0, 2]])
    assert torch.allclose(
        result[..., [3, 4]].sum() - att[..., [3, 4]].sum(),
        att[..., 1].sum(),
    )


def test_link_zero_g_matches_masked_softmax():
    att, logits = _attention()
    zero = link.apply_links(
        att,
        logits,
        [{"move": [1], "copy": [], "new": [3], "g": 0.0}],
    )
    masked_logits = logits.clone()
    masked_logits[..., 1] = -1e4
    expected = torch.softmax(masked_logits, -1)
    assert torch.allclose(zero, expected, atol=1e-5)


def test_link_copy_adds_same_mass_and_keeps_copy_tokens():
    att, logits = _attention()
    result = link.apply_links(
        att,
        logits,
        [{"move": [1], "copy": [2], "new": [3], "g": 1.0}],
    )
    assert result[..., 1].item() == 0.0
    assert result[..., 2].item() > 0.0
    assert torch.allclose(result.sum(-1), torch.ones_like(result[..., 0]))
    assert result[..., 3].item() > att[..., 3].item()


def test_pairs_adjusts_each_pair_independently():
    logits = torch.zeros(1, 1, 1, 4)
    result = link.apply_pairs(logits, [([2], [0]), ([3], [1])])
    assert torch.isclose(result[..., 2] - result[..., 0], torch.tensor(4.0))
    assert torch.isclose(result[..., 3] - result[..., 1], torch.tensor(4.0))


def test_make_links_follows_update_chain():
    links = link.make_links(
        [("t", "u1"), ("u1", "u2")],
        {"t": [10, 11], "u1": [20]},
        {"t": [10, 11, 12], "u1": [20, 21], "u2": [30, 31]},
        {"t": 0, "u1": 1, "u2": 2},
        "T",
        1.0,
        "cpu",
    )
    assert len(links) == 2
    assert links[0]["new"].tolist() == [30, 31]
    assert links[1]["new"].tolist() == [30, 31]
