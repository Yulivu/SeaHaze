"""Supplement 22: proportion-gated link attention."""

from __future__ import annotations

import copy
from typing import Any

from scripts import s16_attention as s16
from scripts import s21_core, s21_link_core

LK: dict[str, Any] = {
    "on": False,
    "bias": None,
    "links": [],
    "pairs": [],
    "hist": None,
    "rec": None,
    "n": 0,
}
N_FULL = 16


def link2_additions(att, links, hist=None, rec=None):
    """Return the unnormalized mass contributed by each link."""
    history_mass = None
    if hist is not None:
        history_mass = att[..., int(hist[0]) : int(hist[1])].sum(-1, keepdim=True).clamp_min(
            1e-12
        )

    additions = []
    for index, link in enumerate(links):
        move_mass = att[..., link["move"]].sum(-1, keepdim=True)
        copy_mass = att[..., link["copy"]].sum(-1, keepdim=True)
        mass = move_mass + copy_mass
        gate = str(link["gate"])
        if gate == "const":
            added = float(link["g"]) * mass
        else:
            if history_mass is None:
                raise ValueError(f"{gate} gate requires an attention history span")
            share = (
                att[..., link["whole"]].sum(-1, keepdim=True) / history_mass
            ).clamp(max=1.0)
            if rec is not None:
                rec.append((index, share[0, :, -1, 0].detach().cpu()))
            weight = share if gate == "share" else (share > 0.5).to(att.dtype)
            added = move_mass + (float(link["g"]) - 1.0) * weight * mass
        additions.append(added)
    return additions


def apply_links2(att, logits, links, hist=None, rec=None):
    """Apply fixed, share-gated, or majority-gated attention links."""
    import torch

    out = att.clone()
    for link in links:
        out[..., link["move"]] = 0.0

    for link, added in zip(
        links,
        link2_additions(att, links, hist=hist, rec=rec),
        strict=True,
    ):
        new_index = link["new"]
        distribution = torch.softmax(logits[..., new_index], dim=-1)
        out[..., new_index] = out[..., new_index] + added * distribution

    return out / out.sum(-1, keepdim=True).clamp_min(1e-30)


def sdpa_link2(module, query, key, value, attention_mask, **kwargs):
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
        logits = s21_link_core.apply_pairs(logits, LK["pairs"])

    attention = torch.softmax(logits, dim=-1)
    if LK["links"]:
        attention = apply_links2(
            attention,
            logits,
            LK["links"],
            hist=LK["hist"],
            rec=LK["rec"],
        )
        LK["n"] += 1
    output = (attention @ v).to(query.dtype)
    return output.transpose(1, 2).contiguous(), None


def register_link2_attention() -> str:
    from transformers import AttentionInterface

    AttentionInterface.register("sdpa_link2", sdpa_link2)
    return "sdpa_link2"


def run_link2(
    model,
    base_cache,
    tail_ids,
    max_new,
    eos_ids,
    *,
    bias=None,
    links=(),
    pairs=(),
    hist=None,
    record=False,
):
    import torch

    links = list(links)
    if any(str(link["gate"]) != "const" for link in links):
        if hist is None or not 0 <= int(hist[0]) < int(hist[1]):
            raise ValueError("non-constant gates require a valid history token span")
        for link in links:
            if int(link["whole"].min()) < int(hist[0]):
                raise ValueError("link target starts before the attention history span")
            if int(link["whole"].max()) >= int(hist[1]):
                raise ValueError("link target ends after the attention history span")

    cache = copy.deepcopy(base_cache)
    s16.CTX.update(bias=None, capture=False)
    s21_core.EX.update(on=False, bias=None, routes=[], adapt=None)
    LK.update(
        on=True,
        bias=bias,
        links=links,
        pairs=list(pairs),
        hist=hist,
        rec=[] if record else None,
        n=0,
    )
    try:
        with torch.inference_mode():
            output = model(
                input_ids=tail_ids if torch.is_tensor(tail_ids) else s16._ids_tensor(tail_ids),
                past_key_values=cache,
                use_cache=True,
            )
            recorded = LK["rec"]
            LK["rec"] = None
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
        LK.update(
            on=False,
            bias=None,
            links=[],
            pairs=[],
            hist=None,
            rec=None,
            n=0,
        )
    if links and calls != N_FULL * steps:
        raise ValueError(f"link2 attention visited {calls}, expected {N_FULL * steps}")
    return generated, first, recorded


def make_links2(edges, what_idx, msg_idx, order, shape, g, gate, device):
    import torch

    if shape not in {"b", "L"}:
        raise ValueError(f"unknown link shape {shape}")
    if gate not in {"const", "share", "major"}:
        raise ValueError(f"unknown link gate {gate}")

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
        whole = {int(value) for value in msg_idx[target]}
        what = {int(value) for value in what_idx.get(target, [])}
        if target in updates or not what:
            move, keep = whole, set()
        elif shape == "b":
            move, keep = what, set()
        else:
            move, keep = what, whole - what
        links.append(
            {
                "move": torch.tensor(sorted(move), dtype=torch.long, device=device),
                "copy": torch.tensor(sorted(keep), dtype=torch.long, device=device),
                "whole": torch.tensor(sorted(whole | what), dtype=torch.long, device=device),
                "new": torch.tensor(
                    sorted(int(value) for value in msg_idx[update]),
                    dtype=torch.long,
                    device=device,
                ),
                "g": float(g),
                "gate": gate,
            }
        )
    return links


def top_share(rec, link_id, k=10):
    import torch

    values = [share for index, share in rec if index == link_id]
    if not values:
        raise ValueError(f"no recorded shares for link {link_id}")
    tensor = torch.cat(values)
    return float(tensor.topk(min(k, tensor.numel())).values.mean())
