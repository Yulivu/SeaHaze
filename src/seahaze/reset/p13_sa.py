"""P13 probability-row transformations, independent of frozen v4."""

from __future__ import annotations

import math


def salience_attention(probabilities, links, *, current, user, visible, variant, fixed_target=None):
    """Apply SA to answer-position rows; reject undefined or overlapping links."""
    import torch

    if variant not in {"SA-1", "SA-2", "SA-3"}:
        raise ValueError("unknown SA variant")
    if not torch.is_tensor(probabilities) or probabilities.ndim < 1 or not probabilities.is_floating_point():
        raise ValueError("attention must be a floating-point tensor")
    if (not torch.isfinite(probabilities).all() or (probabilities < 0).any()
            or ((probabilities.sum(dim=-1) - 1).abs() >= 1e-5).any()):
        raise ValueError("attention rows must be finite normalized probabilities")
    size = probabilities.shape[-1]

    def mask(value):
        value = torch.as_tensor(value, dtype=torch.bool, device=probabilities.device)
        if value.shape != (size,):
            raise ValueError("SA masks must match key length")
        return value

    current, user, visible = mask(current), mask(user), mask(visible)
    if (current & ~user).any() or (current & ~visible).any() or not visible.any():
        raise ValueError("invalid current or visible mask")
    if (probabilities[..., ~visible] != 0).any():
        raise ValueError("invisible keys have nonzero attention")
    if fixed_target is not None and (variant != "SA-2" or not 0 <= fixed_target <= 1):
        raise ValueError("fixed target is only defined for SA-2")
    used, parsed = current.clone(), []
    for link in links:
        old, change = mask(link["old"]), mask(link["change"])
        weight = float(link["p"])
        if (not math.isfinite(weight) or not 0 <= weight <= 1 or not old.any() or not change.any()
                or (old & change).any() or ((old | change) & used).any()
                or ((old | change) & ~user).any() or ((old | change) & ~visible).any()):
            raise ValueError("SA link masks overlap or are invalid")
        used |= old | change
        parsed.append((old, change, weight))
    if not parsed or all(weight == 0 for _, _, weight in parsed):
        return probabilities.clone()

    result = probabilities.clone()
    masses = []
    for old, change, weight in parsed:
        old_mass = probabilities[..., old].sum(dim=-1, keepdim=True)
        change_mass = probabilities[..., change].sum(dim=-1, keepdim=True)
        new_mass = change_mass + weight * old_mass
        result[..., old] = probabilities[..., old] * (1 - weight)
        scaled = probabilities[..., change] * (new_mass / change_mass.clamp_min(torch.finfo(probabilities.dtype).tiny))
        result[..., change] = torch.where(change_mass > 0, scaled, new_mass / int(change.sum()))
        masses.append(new_mass)
    combined = torch.stack(masses, dim=0).sum(dim=0)
    maximum_weight = max(weight for _, _, weight in parsed)
    target = (probabilities[..., current].sum(dim=-1, keepdim=True) * maximum_weight
              if fixed_target is None else torch.full_like(combined, float(fixed_target)))
    if variant != "SA-1":
        relevance = sum((probabilities[..., old].sum(dim=-1, keepdim=True)
                         + probabilities[..., change].sum(dim=-1, keepdim=True)) for old, change, _ in parsed)
        count = sum(int(old.sum() + change.sum()) for old, change, _ in parsed)
        target = torch.where(relevance >= count / int(visible.sum()), target, torch.zeros_like(target))
    remainder = visible & ~user
    available = probabilities[..., remainder].sum(dim=-1, keepdim=True)
    extra = torch.minimum((target - combined).clamp_min(0), 0.9 * available)
    if ((combined == 0) & (extra > 0)).any():
        raise ValueError("SA floor allocation is undefined when all change masses are zero")
    result[..., remainder] = probabilities[..., remainder] * (
        1 - extra / available.clamp_min(torch.finfo(probabilities.dtype).tiny))
    for (_, change, _), mass in zip(parsed, masses, strict=True):
        added = extra * mass / combined.clamp_min(torch.finfo(probabilities.dtype).tiny)
        current_mass = result[..., change].sum(dim=-1, keepdim=True)
        result[..., change] = torch.where(current_mass > 0,
                                         result[..., change] * (1 + added / current_mass.clamp_min(
                                             torch.finfo(probabilities.dtype).tiny)),
                                         added / int(change.sum()))
    if not torch.isfinite(result).all() or ((result.sum(dim=-1) - 1).abs() >= 1e-5).any():
        raise ValueError("SA produced invalid attention")
    return result


def spotlight_attention(probabilities, change, psi):
    """Apply the specified conditional logit boost to a probability row."""
    import torch

    if (not torch.is_tensor(probabilities) or probabilities.ndim < 1 or not probabilities.is_floating_point()
            or not torch.isfinite(probabilities).all() or (probabilities < 0).any()
            or ((probabilities.sum(dim=-1) - 1).abs() >= 1e-5).any() or not 0 < psi < 1):
        raise ValueError("invalid SpotLight probabilities or target")
    change = torch.as_tensor(change, dtype=torch.bool, device=probabilities.device)
    if change.shape != (probabilities.shape[-1],) or not change.any():
        raise ValueError("invalid SpotLight change mask")
    mass = probabilities[..., change].sum(dim=-1, keepdim=True)
    if (mass == 0).any():
        raise ValueError("SpotLight logit boost is undefined for zero change mass")
    factor = torch.where(mass < psi, psi / mass, torch.ones_like(mass))
    result = probabilities.clone()
    result[..., change] *= factor
    return result / result.sum(dim=-1, keepdim=True)
