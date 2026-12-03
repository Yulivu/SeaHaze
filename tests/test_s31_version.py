from __future__ import annotations

import math

import torch

from scripts import s31_version
from scripts.s22_link2 import apply_links2


def _row(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(1, 2, 1, 16, generator=generator)
    att = torch.softmax(logits, dim=-1)
    old = torch.tensor([1, 2, 3], dtype=torch.long)
    new = torch.tensor([7, 8, 9, 10], dtype=torch.long)
    return logits, att, old, new


def test_infinite_ratio_matches_b1_link_for_twenty_rows():
    worst = 0.0
    for seed in range(20):
        logits, att, old, new = _row(seed)
        ours = s31_version.version_sub(
            att, [{"old": old, "new": new}], r=math.inf, g=1
        )
        b1 = apply_links2(
            att.clone(),
            logits,
            [
                {
                    "move": old,
                    "copy": torch.empty(0, dtype=torch.long),
                    "new": new,
                    "g": 1.0,
                    "gate": "const",
                }
            ],
        )
        worst = max(worst, float((ours - b1).abs().max().item()))
    assert worst < 1e-5


def test_rows_meeting_the_ratio_are_unchanged():
    _logits, att, old, new = _row(7)
    ratio = 7.39
    a_old = att[..., old].sum(-1, keepdim=True)
    a_new = att[..., new].sum(-1, keepdim=True)
    violated = a_new < ratio * a_old
    out = s31_version.version_sub(
        att, [{"old": old, "new": new}], r=ratio, g=1
    )
    unchanged = ~violated
    mask = unchanged.expand_as(att)
    assert torch.equal(out[mask], att[mask])
    assert not torch.equal(out, att)


def test_g_one_preserves_tokens_outside_old_and_new():
    _logits, att, old, new = _row(11)
    out = s31_version.version_sub(
        att, [{"old": old, "new": new}], r=math.inf, g=1
    )
    keep = torch.ones(att.shape[-1], dtype=torch.bool)
    keep[old] = False
    keep[new] = False
    assert torch.allclose(out[..., keep], att[..., keep], atol=0)


def test_changed_rows_have_ratio_and_unit_sum():
    _logits, att, old, new = _row(13)
    ratio = 54.6
    out = s31_version.version_sub(
        att, [{"old": old, "new": new}], r=ratio, g=1
    )
    a_old = att[..., old].sum(-1)
    a_new = att[..., new].sum(-1)
    changed = (a_new < ratio * a_old).view(-1)
    rows = out.view(-1, att.shape[-1])[changed]
    old_share = rows[:, old].sum(-1)
    new_share = rows[:, new].sum(-1)
    assert torch.allclose(new_share / old_share, torch.full_like(new_share, ratio), atol=1e-4)
    assert torch.allclose(rows.sum(-1), torch.ones_like(new_share), atol=1e-5)
