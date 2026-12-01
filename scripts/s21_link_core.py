"""Supplement 21 addendum: link attention implementation."""

from __future__ import annotations

import copy
from typing import Any

from scripts import s16_attention as s16
from scripts import s21_core

LK: dict[str, Any] = {
    "on": False,
    "bias": None,
    "links": [],
    "pairs": [],
    "last_only": False,
    "n": 0,
}
N_FULL = 16


def apply_links(att, logits, links):
    import torch

    out = att.clone()
    for link in links:
        move = link["move"]
        out[..., move] = 0.0
    for link in links:
        if float(link["g"]) == 0.0:
            continue
        move = link["move"]
        copy_idx = link["copy"]
        new_idx = link["new"]
        mass = att[..., move].sum(-1, keepdim=True)
        if len(copy_idx):
            mass = mass + att[..., copy_idx].sum(-1, keepdim=True)
        pi = torch.softmax(logits[..., new_idx], dim=-1)
        out[..., new_idx] = out[..., new_idx] + float(link["g"]) * mass * pi
    return out / out.sum(-1, keepdim=True).clamp_min(1e-30)


def apply_pairs(logits, pairs, m=4.0, cap=8.0):
    import torch

    out = logits.clone()
    for content, old in pairs:
        delta = torch.logsumexp(out[..., content], -1, keepdim=True) - torch.logsumexp(
            out[..., old],
            -1,
            keepdim=True,
        )
        beta = ((float(m) - delta) / 2).clamp(min=0.0, max=float(cap))
        out[..., content] = out[..., content] + beta
        out[..., old] = out[..., old] - beta
    return out


def sdpa_link(module, query, key, value, attention_mask, **kwargs):
    import torch

    if not LK["on"]:
        return s21_core.sdpa_fwd(module, query, key, value, attention_mask, **kwargs)
    repetitions = query.shape[1] // key.shape[1]
    q = query.float()
    k = key.repeat_interleave(repetitions, dim=1).float()
    v = value.repeat_interleave(repetitions, dim=1).float()
    query_length, key_length = q.shape[-2], k.shape[-2]
    scale = kwargs.get("scaling") or getattr(module, "scaling", None)
    if scale is None:
        scale = q.shape[-1] ** -0.5
    logits = (q @ k.transpose(-1, -2)) * scale
    logits = logits + s16._to_float_mask(
        attention_mask,
        query_length,
        key_length,
        q.device,
        torch.float32,
    )
    if LK["bias"] is not None:
        logits = logits + LK["bias"][:key_length].to(logits.device, logits.dtype).view(
            1, 1, 1, key_length
        )
    if LK["pairs"]:
        if LK["last_only"]:
            adjusted = logits.clone()
            adjusted[..., -1:, :] = apply_pairs(adjusted[..., -1:, :], LK["pairs"])
            logits = adjusted
        else:
            logits = apply_pairs(logits, LK["pairs"])
    att = torch.softmax(logits, dim=-1)
    if LK["links"]:
        att = apply_links(att, logits, LK["links"])
        LK["n"] += 1
    output = (att @ v).to(query.dtype)
    return output.transpose(1, 2).contiguous(), None


def register_link_attention() -> str:
    from transformers import AttentionInterface

    AttentionInterface.register("sdpa_link", sdpa_link)
    return "sdpa_link"


def run_link(
    model,
    base_cache,
    tail_ids,
    max_new,
    eos_ids,
    *,
    bias=None,
    links=(),
    pairs=(),
    last_only=False,
):
    import torch

    cache = copy.deepcopy(base_cache)
    s16.CTX.update(bias=None, capture=False)
    s21_core.EX.update(on=False, bias=None, routes=[], adapt=None)
    LK.update(
        on=True,
        bias=bias,
        links=list(links),
        pairs=list(pairs),
        last_only=last_only,
        n=0,
    )
    try:
        with torch.inference_mode():
            output = model(
                input_ids=tail_ids if torch.is_tensor(tail_ids) else s16._ids_tensor(tail_ids),
                past_key_values=cache,
                use_cache=True,
            )
            first = output.logits[0, -1].float().cpu()
            generated = []
            steps = 1
            if max_new:
                for _ in range(max_new):
                    next_token = output.logits[0, -1].argmax().view(1, 1)
                    token = int(next_token.item())
                    if token in eos_ids:
                        break
                    generated.append(token)
                    output = model(
                        input_ids=next_token,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    steps += 1
            calls = LK["n"]
    finally:
        LK.update(on=False, bias=None, links=[], pairs=[], last_only=False, n=0)
    if links:
        if calls != N_FULL * steps:
            raise ValueError(f"link attention visited {calls}, expected {N_FULL * steps}")
    return generated, first


def idx_from_bias(bias_m1, bias_m1r):
    whole = set((bias_m1 <= -1e3).nonzero().flatten().tolist())
    what = set((bias_m1r <= -1e3).nonzero().flatten().tolist())
    new = set((bias_m1r > 0.5).nonzero().flatten().tolist())
    whole |= what
    if len(whole) <= 2 or len(new) <= 2 or whole & new:
        raise ValueError("invalid M1/M1-r spans for link construction")
    return whole, what, new


def make_links(edges, what_idx, msg_idx, order, shape, g, device):
    import torch

    if shape not in {"b", "T", "L"}:
        raise ValueError(f"unknown link shape {shape}")
    next_update = {}
    for target, update in edges:
        if order[update] <= order[target]:
            raise ValueError("link update must follow its target")
        if target not in next_update or order[update] > order[next_update[target]]:
            next_update[target] = update
    updates = {update for _target, update in edges}
    links = []
    for target in next_update:
        update = next_update[target]
        while update in next_update:
            update = next_update[update]
        whole = set(int(value) for value in msg_idx[target])
        what = set(int(value) for value in what_idx.get(target, []))
        if target in updates or shape == "T" or not what:
            move, keep = whole, set()
        elif shape == "b":
            move, keep = what, set()
        else:
            move, keep = what, whole - what
        links.append(
            {
                "move": torch.tensor(sorted(move), dtype=torch.long, device=device),
                "copy": torch.tensor(sorted(keep), dtype=torch.long, device=device),
                "new": torch.tensor(
                    sorted(int(value) for value in msg_idx[update]),
                    dtype=torch.long,
                    device=device,
                ),
                "g": float(g),
            }
        )
    return links
