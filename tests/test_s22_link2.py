from __future__ import annotations

import pytest
import torch

from scripts import s21_link_core
from scripts.s22_link2 import apply_links2, link2_additions, make_links2, top_share


def _tokens(values):
    return torch.tensor(sorted(values), dtype=torch.long)


def _link(move, copy, whole, new, g=4.0, gate="const"):
    return {
        "move": _tokens(move),
        "copy": _tokens(copy),
        "whole": _tokens(whole),
        "new": _tokens(new),
        "g": g,
        "gate": gate,
    }


def _inputs(attention):
    att = torch.tensor(attention, dtype=torch.float32).view(1, 1, 1, -1)
    logits = torch.log(att.clamp_min(1e-30))
    return att, logits


def test_rows_normalize_and_move_is_removed():
    att, logits = _inputs([[0.10, 0.20, 0.30, 0.40]])
    link = _link([0], [], [0], [2], g=3.0)
    result = apply_links2(att, logits, [link])

    assert torch.allclose(result.sum(-1), torch.ones_like(result.sum(-1)), atol=1e-6)
    assert result[..., [0]].abs().max().item() < 1e-7


@pytest.mark.parametrize("g", [0.0, 1.0, 4.0, 16.0])
def test_constant_gate_matches_previous_link(g):
    att, logits = _inputs([[0.15, 0.25, 0.35, 0.25]])
    old = [
        {
            "move": _tokens([1]),
            "copy": _tokens([2]),
            "new": _tokens([3]),
            "g": g,
        }
    ]
    new = [_link([1], [2], [1, 2], [3], g=g, gate="const")]

    expected = s21_link_core.apply_links(att, logits, old)
    actual = apply_links2(att, logits, new)
    assert torch.allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("gate", ["share", "major"])
@pytest.mark.parametrize("shape", ["b", "L"])
def test_g_one_is_equivalent_to_plain_b(gate, shape):
    att, logits = _inputs([[0.10, 0.15, 0.20, 0.25, 0.30]])
    if shape == "b":
        candidate = _link([1], [], [1, 2], [4], g=1.0, gate=gate)
    else:
        candidate = _link([1], [2], [1, 2], [4], g=1.0, gate=gate)
    reference = _link([1], [], [1, 2], [4], g=1.0, gate="const")

    actual = apply_links2(att, logits, [candidate], hist=(0, 4))
    expected = apply_links2(att, logits, [reference], hist=(0, 4))
    assert torch.allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("gate", ["share", "major"])
def test_full_share_gives_full_increase_to_update(gate):
    att, logits = _inputs([[0.25, 0.0, 0.25, 0.50]])
    link = _link([0], [1], [0, 1], [2], g=4.0, gate=gate)
    added = link2_additions(att, [link], hist=(0, 2))[0]

    # m_move = .25 and full share adds another (g - 1) * .25.
    assert added.item() == pytest.approx((4.0 - 1.0) * 0.25 + 0.25, abs=1e-5)


def test_majority_gate_only_amplifies_rule_above_half():
    att = torch.tensor([[0.30, 0.10, 0.10, 0.30, 0.20]], dtype=torch.float32).view(
        1, 1, 1, -1
    )
    first = _link([0], [], [0], [4], g=4.0, gate="major")
    second = _link([1], [], [1], [3], g=4.0, gate="major")
    additions = link2_additions(att, [first, second], hist=(0, 3))

    # First rule has share 0.6 and second has share 0.4; only the first is gated.
    assert additions[0].item() == pytest.approx(0.30 + 3.0 * 0.30)
    assert additions[1].item() == pytest.approx(0.10)


def test_disjoint_rule_shares_sum_at_most_one():
    att = torch.tensor([[0.15, 0.20, 0.25, 0.10, 0.30]], dtype=torch.float32).view(
        1, 1, 1, -1
    )
    logits = torch.log(att)
    record = []
    links = [
        _link([0], [], [0], [4], g=2.0, gate="share"),
        _link([1], [], [1], [3], g=2.0, gate="share"),
    ]
    apply_links2(att, logits, links, hist=(0, 3), rec=record)
    shares = [value for _index, value in record]
    assert sum(float(value.item()) for value in shares) <= 1.0


def test_make_links2_carries_whole_and_gate():
    links = make_links2(
        edges=[("T", "U")],
        what_idx={"T": [2]},
        msg_idx={"T": [1, 2, 3], "U": [5, 6]},
        order={"T": 0, "U": 1},
        shape="L",
        g=16,
        gate="share",
        device="cpu",
    )
    assert links[0]["whole"].tolist() == [1, 2, 3]
    assert links[0]["move"].tolist() == [2]
    assert links[0]["copy"].tolist() == [1, 3]
    assert links[0]["new"].tolist() == [5, 6]
    assert links[0]["gate"] == "share"


def test_top_share_averages_largest_heads():
    record = [(0, torch.tensor([0.1, 0.9, 0.3]))]
    assert top_share(record, 0, k=2) == pytest.approx(0.6)
