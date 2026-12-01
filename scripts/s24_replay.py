"""Supplement 24: counterfactual replay and D16 link selection."""

from __future__ import annotations

import copy

from scripts import s16_attention as s16
from scripts import s21_core, s22_link2

N_FULL = 16


def dependence(nll_none, nll_link):
    """Largest positive NLL increase caused by one rule link."""
    return float((nll_link - nll_none).clamp(min=0).max())


def pick_theta(negatives, max_fire=10):
    """Return the first value strictly above the allowed firing count."""
    values = sorted((float(value) for value in negatives), reverse=True)
    if len(values) <= max_fire:
        raise ValueError("theta requires more observations than max_fire")
    return values[max_fire]


def replay(model, base_cache, tail_ids, draft_ids, links=()):
    """Replay a draft under the same cached prefix and return token NLL/hit."""
    import torch

    if not draft_ids:
        raise ValueError("replay draft must not be empty")
    cache = copy.deepcopy(base_cache)
    s16.CTX.update(bias=None, capture=False)
    s21_core.EX.update(on=False, bias=None, routes=[], adapt=None)
    s22_link2.LK.update(
        on=True,
        bias=None,
        links=list(links),
        pairs=[],
        hist=None,
        rec=None,
        n=0,
    )
    try:
        ids = tail_ids if torch.is_tensor(tail_ids) else s16._ids_tensor(tail_ids)
        draft = torch.tensor([draft_ids], dtype=torch.long, device=ids.device)
        with torch.inference_mode():
            output = model(
                torch.cat([ids, draft], dim=1),
                past_key_values=cache,
                use_cache=True,
            )
        calls = s22_link2.LK["n"]
    finally:
        s22_link2.LK.update(
            on=False,
            bias=None,
            links=[],
            pairs=[],
            hist=None,
            rec=None,
            n=0,
        )
    if links and calls != N_FULL:
        raise ValueError(f"replay visited {calls} full-attention layers, expected {N_FULL}")
    count = draft.shape[1]
    logits = output.logits[0, -count - 1 : -1].float()
    if logits.shape[0] != count:
        raise ValueError(f"replay logits have {logits.shape[0]} rows, expected {count}")
    nll = -torch.log_softmax(logits, dim=-1).gather(
        1, draft[0].unsqueeze(1)
    ).squeeze(1)
    hit = logits.argmax(-1) == draft[0]
    return nll.cpu(), hit.cpu()


def _rule_link(rule, shape, g, device):
    target = int(rule["rule_index"])
    update = int(rule["update_index"])
    return s22_link2.make_links2(
        edges=[(target, update)],
        what_idx={target: list(rule["action"])},
        msg_idx={target: list(rule["msg"]), update: list(rule["update"])},
        order={target: target, update: update},
        shape=shape,
        g=g,
        gate="const",
        device=device,
    )[0]


def build_d16_links(rules, d_values, theta, device="cuda:0"):
    """Build D16 links: one L16 winner, b1 everywhere else."""
    if len(rules) != len(d_values):
        raise ValueError("rules and D values must have equal length")
    best = max(range(len(rules)), key=lambda index: (float(d_values[index]), -index))
    fire = float(d_values[best]) > float(theta)
    links = []
    for index, rule in enumerate(rules):
        shape = "L" if fire and index == best else "b"
        g = 16.0 if fire and index == best else 1.0
        links.append(_rule_link(rule, shape, g, device))
    return links, (best if fire else None)
