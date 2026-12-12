import math

import torch

from scripts import s31_version
from scripts.reset_v4_switches import V4Switches, apply


def row():
    return torch.tensor([[0.0, 0.05, 0.05, 0.05, 0.1, 0.75]])


def link(**extra):
    return {"old": [1], "new": [2], **extra}


def test_default_is_frozen_v4():
    att, ln = row(), link()
    got = apply(att, [ln], V4Switches())
    want = s31_version.version_sub(att, [ln], r=math.exp(4), g=16.0, user_mask=None)
    assert torch.allclose(got, want)


def test_default_parameters_match_frozen_v4():
    cfg = V4Switches()
    assert math.isclose(cfg.r, math.exp(4)) and cfg.g == 16.0


def test_suppress_only_moves_old_mass_without_touching_new():
    att, ln = row(), link()
    got = apply(att, [ln], V4Switches(suppress_only=True))
    assert torch.allclose(got.sum(-1), torch.ones(1))
    assert got[..., 1].item() == 0
    assert math.isclose(got[..., 2].item(), att[..., 2].item(), rel_tol=1e-6)


def test_amplify_only_raises_new_without_dropping_old():
    att, ln = row(), link(r=4.0)
    got = apply(att, [ln], V4Switches(amplify_only=True, r=4.0))
    assert torch.allclose(got.sum(-1), torch.ones(1))
    assert got[..., 2].item() > att[..., 2].item()
    assert math.isclose(got[..., 1].item(), att[..., 1].item(), rel_tol=1e-6)


def test_revoke_switch_only_affects_revoke_links():
    att = row()
    revoke = link(operation="revoke")
    other = {"old": [0], "new": [3], "operation": "revise"}
    got = apply(att, [revoke, other], V4Switches(revoke_suppress_only=True))
    assert got[..., 1].item() == 0
    assert torch.allclose(got.sum(-1), torch.ones(1))


def test_amplify_user_changes_source_set():
    att = torch.tensor([[0.0, 0.05, 0.05, 0.05, 0.1, 0.75]])
    ln = link(r=4.0)
    mask = torch.tensor([False, False, False, False, True, True])
    no_user = apply(att, [ln], V4Switches(amplify_only=True, r=4.0), mask)
    with_user = apply(att, [ln], V4Switches(amplify_only=True, r=4.0, amplify_user=True), mask)
    assert not torch.allclose(no_user, with_user)
