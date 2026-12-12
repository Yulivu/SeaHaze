"""V4 attention switches; default is byte-for-byte frozen v4 behaviour."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from scripts import s31_version


@dataclass(frozen=True)
class V4Switches:
    suppress_only: bool = False
    amplify_only: bool = False
    revoke_suppress_only: bool = False
    amplify_user: bool = False
    g: float = 16.0
    r: float = math.exp(4)

    def __post_init__(self):
        if self.suppress_only and self.amplify_only:
            raise ValueError("suppress_only and amplify_only are exclusive")
        if self.g < 1 or self.r <= 0:
            raise ValueError("g and r must be positive")


def _rest_scale(att, old, new, mask):
    rest = torch.ones(att.shape[-1], dtype=torch.bool, device=att.device)
    rest[old] = False
    rest[new] = False
    if mask is not None:
        rest &= ~mask
    return rest


def _suppress_old(out, link, mask):
    old, new = link["old"], link["new"]
    a_old = out[..., old].sum(-1, keepdim=True)
    rest = _rest_scale(out, old, new, mask)
    if not bool(rest.any()) or not bool((a_old > 0).any()):
        return out
    out = out.clone()
    out[..., old] = 0
    out[..., rest] += a_old * out[..., rest] / out[..., rest].sum(-1, keepdim=True)
    return out


def _amplify_new(out, link, cfg, mask):
    old, new = link["old"], link["new"]
    a_old = out[..., old].sum(-1, keepdim=True)
    a_new = out[..., new].sum(-1, keepdim=True)
    target = cfg.r * a_old
    need = (target - a_new).clamp_min(0)
    rest = _rest_scale(out, old, new, None if cfg.amplify_user else mask)
    if not bool(rest.any()) or not bool((need > 0).any()):
        return out
    out = out.clone()
    a_rest = out[..., rest].sum(-1, keepdim=True)
    take = torch.minimum(need, 0.9 * a_rest)
    out[..., rest] -= take * out[..., rest] / a_rest.clamp_min(1e-30)
    out[..., new] += take
    return out


def apply(att, links, cfg, user_mask=None):
    mask = None if user_mask is None else torch.as_tensor(user_mask, dtype=torch.bool)
    if not (cfg.suppress_only or cfg.amplify_only or cfg.revoke_suppress_only):
        return s31_version.version_sub(att, links, r=cfg.r, g=cfg.g, user_mask=mask)
    out = att.clone()
    for link in links:
        if cfg.revoke_suppress_only and link.get("operation") != "revoke":
            out = s31_version.version_sub(out, [link], r=cfg.r, g=cfg.g, user_mask=mask)
        elif cfg.suppress_only:
            out = _suppress_old(out, link, mask)
        elif cfg.amplify_only:
            out = _amplify_new(out, link, cfg, mask)
        else:
            out = _suppress_old(out, link, mask)
    return out
