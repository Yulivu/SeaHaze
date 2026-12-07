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


def test_vs_p_matches_vs_when_user_mask_is_empty():
    _logits, att, old, new = _row(17)
    link = [{"old": old, "new": new}]
    vs = s31_version.version_sub(att, link, r=math.inf, g=16)
    vs_p = s31_version.version_sub_protected(
        att,
        link,
        r=math.inf,
        g=16,
        user_mask=torch.zeros(att.shape[-1], dtype=torch.bool),
    )
    assert torch.allclose(vs_p, vs, atol=1e-5)


def test_vs_p_matches_vs_when_g_is_one():
    _logits, att, old, new = _row(19)
    mask = torch.tensor(
        [True, True, False, False, True, False, False, True,
         False, False, True, False, True, False, True, False]
    )
    link = [{"old": old, "new": new}]
    vs = s31_version.version_sub(att, link, r=math.exp(4), g=1)
    vs_p = s31_version.version_sub_protected(
        att, link, r=math.exp(4), g=1, user_mask=mask
    )
    assert torch.allclose(vs_p, vs, atol=1e-5)


def test_vs_p_keeps_user_tokens_unchanged_on_changed_rows():
    _logits, att, old, new = _row(23)
    mask = torch.tensor(
        [True, False, True, False, True, True, False, False,
         False, True, False, False, True, False, True, False]
    )
    out = s31_version.version_sub_protected(
        att,
        [{"old": old, "new": new}],
        r=math.inf,
        g=16,
        user_mask=mask,
    )
    changed = torch.any((out - att).abs() > 1e-7, dim=-1)
    assert changed.any()
    fixed = mask.clone()
    fixed[old] = False
    fixed[new] = False
    assert torch.equal(out[..., fixed], att[..., fixed])


def test_vs_p_rows_sum_to_one():
    _logits, att, old, new = _row(29)
    mask = torch.tensor(
        [True, False, True, False, False, True, False, False,
         True, False, False, True, False, True, False, False]
    )
    out = s31_version.version_sub_protected(
        att,
        [{"old": old, "new": new}],
        r=math.exp(4),
        g=16,
        user_mask=mask,
    )
    assert torch.allclose(out.sum(-1), torch.ones_like(out.sum(-1)), atol=1e-5)


def test_aggregate_version_sub_preserves_user_tokens_and_sums_to_one():
    _logits, att, old, new = _row(31)
    second_old = torch.tensor([4, 5], dtype=torch.long)
    second_new = torch.tensor([11, 12], dtype=torch.long)
    mask = torch.tensor(
        [True, False, True, False, True, True, False, False,
         True, False, False, True, False, True, False, True]
    )
    links = [
        {"old": old, "new": new},
        {"old": second_old, "new": second_new},
    ]
    out = s31_version.version_sub_aggregate(
        att,
        links,
        r=math.exp(4),
        g=16,
        user_mask=mask,
    )
    fixed = mask.clone()
    for link in links:
        fixed[link["old"]] = False
        fixed[link["new"]] = False
    assert torch.equal(out[..., fixed], att[..., fixed])
    assert torch.allclose(out.sum(-1), torch.ones_like(out.sum(-1)), atol=1e-5)


def test_user_mask_uses_only_user_content_spans():
    prepared = {
        "full_ids": list(range(12)),
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "first user"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "last user"},
        ],
        "message_token_spans": [(0, 2), (2, 5), (5, 7), (7, 10)],
    }
    mask = s31_version.user_mask_for_prepared(prepared)
    assert torch.equal(
        mask,
        torch.tensor(
            [False, False, True, True, True, False, False, True, True, True,
             False, False]
        ),
    )


def test_user_mask_skips_empty_user_content():
    prepared = {
        "full_ids": list(range(6)),
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "query"},
        ],
        "message_token_spans": [(0, 1), (0, 0), (1, 3), (3, 5)],
    }
    mask = s31_version.user_mask_for_prepared(prepared)
    assert torch.equal(
        mask,
        torch.tensor([False, False, False, True, True, False]),
    )
