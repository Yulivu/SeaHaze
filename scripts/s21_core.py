"""Supplement 21 explicit attention, route transfer, and cache helpers."""

from __future__ import annotations

import copy
from typing import Any

from scripts import s16_attention as s16

EX: dict[str, Any] = {"on": False, "bias": None, "routes": [], "adapt": None}
VS: dict[str, Any] = {"on": False, "att": {}, "gate": {}, "oproj": {}}
ATTENTION_NAME = "sdpa_fwd"


def apply_routes(att, logits, routes):
    import torch

    new = att.clone()
    for old_idx, new_idx in routes:
        old = torch.as_tensor(old_idx, dtype=torch.long, device=att.device)
        new_index = torch.as_tensor(new_idx, dtype=torch.long, device=att.device)
        mass = att[..., old].sum(dim=-1, keepdim=True)
        pi = torch.softmax(logits[..., new_index], dim=-1)
        new[..., old] = 0.0
        new[..., new_index] = new[..., new_index] + mass * pi
    return new


def apply_adapt(logits, adapt):
    import torch

    if adapt is None:
        return logits
    target = logits[..., -1:, :] if adapt["last_only"] else logits
    z = target.clone()
    content = torch.as_tensor(adapt["C"], dtype=torch.long, device=z.device)
    old = torch.as_tensor(adapt["O"], dtype=torch.long, device=z.device)
    delta = torch.logsumexp(z[..., content], dim=-1, keepdim=True) - torch.logsumexp(
        z[..., old],
        dim=-1,
        keepdim=True,
    )
    beta = ((adapt["m"] - delta) / 2).clamp(min=0.0, max=float(adapt["cap"]))
    z[..., content] = z[..., content] + beta
    z[..., old] = z[..., old] - beta
    if not adapt["last_only"]:
        return z
    out = logits.clone()
    out[..., -1:, :] = z
    return out


def explicit_attention(module, query, key, value, attention_mask, **kwargs):
    import torch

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
    if EX["bias"] is not None:
        logits = logits + EX["bias"][:key_length].to(logits.device, logits.dtype).view(
            1, 1, 1, key_length
        )
    if EX["adapt"] is not None:
        logits = apply_adapt(logits, EX["adapt"])
    att = torch.softmax(logits, dim=-1)
    if EX["routes"]:
        att = apply_routes(att, logits, EX["routes"])
    output = (att @ v).to(query.dtype)
    return output.transpose(1, 2).contiguous(), None


def sdpa_fwd(module, query, key, value, attention_mask, **kwargs):
    import torch

    if VS["on"]:
        repetitions = query.shape[1] // key.shape[1]
        repeated_key = key.repeat_interleave(repetitions, dim=1).float()
        last_query = query[:, :, -1:, :].float()
        scale = kwargs.get("scaling") or getattr(module, "scaling", 1.0)
        VS["att"][int(module.layer_idx)] = torch.softmax(
            (last_query @ repeated_key.transpose(-1, -2)) * scale,
            dim=-1,
        )[0, :, 0]
    if EX["on"]:
        return explicit_attention(module, query, key, value, attention_mask, **kwargs)
    return s16.sdpa_bias_capture(module, query, key, value, attention_mask, **kwargs)


def register_attention() -> str:
    from transformers import AttentionInterface

    AttentionInterface.register(ATTENTION_NAME, sdpa_fwd)
    return ATTENTION_NAME


def read_prefix(model, prefix_ids):
    import torch

    s16._reset_ctx()
    with torch.inference_mode():
        output = model(
            input_ids=prefix_ids if torch.is_tensor(prefix_ids) else s16._ids_tensor(prefix_ids),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
    del output
    return cache


def greedy_from_cache(model, base_cache, tail_ids, bias_vec, max_new, eos_ids):
    import torch

    cache = copy.deepcopy(base_cache)
    s16.CTX.update(bias=bias_vec, capture=False)
    generated = []
    try:
        with torch.inference_mode():
            output = model(
                input_ids=tail_ids if torch.is_tensor(tail_ids) else s16._ids_tensor(tail_ids),
                past_key_values=cache,
                use_cache=True,
            )
            for _ in range(max_new):
                next_token = output.logits[0, -1].argmax().view(1, 1)
                token_id = int(next_token.item())
                if token_id in eos_ids:
                    break
                generated.append(token_id)
                output = model(
                    input_ids=next_token,
                    past_key_values=cache,
                    use_cache=True,
                )
    finally:
        s16.CTX["bias"] = None
    return generated


def run_condition(
    model,
    base_cache,
    tail_ids,
    bias_vec,
    routes,
    max_new,
    eos_ids,
    adapt=None,
    return_first=False,
):
    import torch

    cache = copy.deepcopy(base_cache)
    s16.CTX.update(bias=None, capture=False)
    EX.update(on=True, bias=bias_vec, routes=routes or [], adapt=adapt)
    try:
        with torch.inference_mode():
            output = model(
                input_ids=tail_ids if torch.is_tensor(tail_ids) else s16._ids_tensor(tail_ids),
                past_key_values=cache,
                use_cache=True,
            )
            if adapt is not None and adapt["last_only"]:
                EX["adapt"] = None
            first = output.logits[0, -1].float() if return_first else None
            generated = []
            for _ in range(max_new):
                next_token = output.logits[0, -1].argmax().view(1, 1)
                token_id = int(next_token.item())
                if token_id in eos_ids:
                    break
                generated.append(token_id)
                output = model(
                    input_ids=next_token,
                    past_key_values=cache,
                    use_cache=True,
                )
    finally:
        EX.update(on=False, bias=None, routes=[], adapt=None)
    return generated, first


def resolve_routes(edges, old_tokens, message_tokens, order):
    next_update = {}
    for target, update in edges:
        if order[update] <= order[target]:
            raise ValueError("update must follow the message it changes")
        if target not in next_update or order[update] > order[next_update[target]]:
            next_update[target] = update
    routes = []
    for target in next_update:
        update = next_update[target]
        seen = set()
        while update in next_update:
            if update in seen:
                raise ValueError("cycle in update route graph")
            seen.add(update)
            update = next_update[update]
        routes.append((old_tokens[target], message_tokens[update]))
    old = {int(index) for value, _ in routes for index in value}
    new = {int(index) for _, value in routes for index in value}
    if old & new:
        raise ValueError("old and final update token spans overlap")
    return routes


def reset_execution_state() -> None:
    EX.update(on=False, bias=None, routes=[], adapt=None)
    VS.update(on=False, att={}, gate={}, oproj={})
