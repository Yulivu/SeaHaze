#!/usr/bin/env python3
"""Supplement 31: version-substitution attention and setup selection."""

from __future__ import annotations

import math

import torch

from scripts import s16_attention as s16


def version_sub(att, links, r, g, user_mask=None):
    """Replace old-value attention mass, optionally keeping user tokens fixed."""
    out = att.clone()
    if user_mask is not None:
        user_mask = torch.as_tensor(user_mask, dtype=torch.bool, device=att.device)
        if user_mask.ndim != 1 or user_mask.numel() != att.shape[-1]:
            raise ValueError("user mask must match the attention key length")
        if not bool(user_mask.any().item()):
            user_mask = None
    for link in links:
        old = link["old"]
        new = link["new"]
        ratio = float(link.get("r", r))
        a_old = out[..., old].sum(-1, keepdim=True)
        a_new = out[..., new].sum(-1, keepdim=True)
        total = a_old + a_new
        if ratio == float("inf"):
            violated = a_old > 0
        else:
            violated = a_new < ratio * a_old
        scaled = (
            total
            if g == 1
            else g * total / (1 + (g - 1) * total)
        )
        if ratio == float("inf"):
            new_share = scaled
        else:
            new_share = scaled * ratio / (1 + ratio)
        old_share = scaled - new_share
        if user_mask is None:
            untouched = out * ((1 - scaled) / (1 - total).clamp_min(1e-30))
            rest_scale = None
        else:
            rest = ~user_mask
            rest[old] = False
            rest[new] = False
            a_rest = out[..., rest].sum(-1, keepdim=True)
            extra = (scaled - total).clamp_min(0)
            taken = torch.minimum(extra, 0.9 * a_rest)
            scaled = total + taken
            rest_scale = (a_rest - taken) / a_rest.clamp_min(1e-30)
            new_share = scaled * ratio / (1 + ratio)
            old_share = scaled - new_share
            untouched = out.clone()
            untouched[..., rest] = out[..., rest] * rest_scale
        untouched[..., new] = out[..., new] * (
            new_share / a_new.clamp_min(1e-30)
        )
        untouched[..., old] = out[..., old] * (
            old_share / a_old.clamp_min(1e-30)
        )
        out = torch.where(violated, untouched, out)
    return out


def version_sub_aggregate(att, links, r, g, user_mask=None):
    """Amplify all detected old/new pairs once, then allocate by ratio."""
    out = att.clone()
    if not links:
        return out
    old = sorted({int(value) for link in links for value in link["old"]})
    new = sorted({int(value) for link in links for value in link["new"]})
    if set(old) & set(new):
        raise ValueError("old and new attention spans overlap")
    if user_mask is not None:
        user_mask = torch.as_tensor(user_mask, dtype=torch.bool, device=att.device)
        if user_mask.ndim != 1 or user_mask.numel() != att.shape[-1]:
            raise ValueError("user mask must match the attention key length")
        if not bool(user_mask.any().item()):
            user_mask = None
    a_old = out[..., old].sum(-1, keepdim=True)
    a_new = out[..., new].sum(-1, keepdim=True)
    total = a_old + a_new
    ratio = float(r)
    violated = a_new < ratio * a_old if math.isfinite(ratio) else a_old > 0
    scaled = total if g == 1 else g * total / (1 + (g - 1) * total)
    if user_mask is None:
        untouched = out * ((1 - scaled) / (1 - total).clamp_min(1e-30))
    else:
        rest = ~user_mask
        rest[old] = False
        rest[new] = False
        a_rest = out[..., rest].sum(-1, keepdim=True)
        extra = (scaled - total).clamp_min(0)
        taken = torch.minimum(extra, 0.9 * a_rest)
        scaled = total + taken
        untouched = out.clone()
        untouched[..., rest] = out[..., rest] * (
            (a_rest - taken) / a_rest.clamp_min(1e-30)
        )
    new_share = scaled if ratio == float("inf") else scaled * ratio / (1 + ratio)
    old_share = scaled - new_share
    untouched[..., new] = out[..., new] * (
        new_share / a_new.clamp_min(1e-30)
    )
    untouched[..., old] = out[..., old] * (
        old_share / a_old.clamp_min(1e-30)
    )
    return torch.where(violated, untouched, out)


def version_sub_protected(att, links, r, g, user_mask):
    """VS-P: take amplification mass only from non-user tokens."""
    return version_sub(att, links, r, g, user_mask=user_mask)


def user_mask_for_prepared(prepared, length=None, *, device="cpu"):
    """Map rendered user-message content spans to a key-position mask."""
    total = int(len(prepared["full_ids"]) if length is None else length)
    mask = torch.zeros(total, dtype=torch.bool, device=device)
    for message, (start, end) in zip(
        prepared["messages"],
        prepared["message_token_spans"],
        strict=True,
    ):
        if message["role"] != "user":
            continue
        start, end = int(start), int(end)
        if start == end:
            continue
        if not 0 <= start < end <= total:
            raise ValueError("user token span falls outside the attention keys")
        mask[start:end] = True
    return mask


def _indices(values):
    return torch.tensor(
        sorted(set(int(value) for value in values)),
        dtype=torch.long,
        device="cuda:0",
    )


def make_link(rule, ratio=None):
    old = list(range(int(rule["action"][0]), int(rule["action"][-1]) + 1))
    new = list(rule["update"])
    link = {"old": _indices(old), "new": _indices(new)}
    if ratio is not None:
        link["r"] = float(ratio)
    return link


def substitution_links(rules, ratios):
    return [
        make_link(rule, ratio)
        for rule, ratio in zip(rules, ratios, strict=True)
    ]


def _attention(module, query, key, value, attention_mask, **kwargs):
    repetitions = query.shape[1] // key.shape[1]
    q = query.float()
    expanded_key = key.repeat_interleave(repetitions, dim=1)
    expanded_value = value.repeat_interleave(repetitions, dim=1)
    scaling = kwargs.get("scaling") or getattr(module, "scaling", None)
    if scaling is None:
        scaling = q.shape[-1] ** -0.5
    scores = (
        q @ expanded_key.float().transpose(-1, -2)
    ) * scaling + s16._to_float_mask(
        attention_mask,
        q.shape[-2],
        expanded_key.shape[-2],
        q.device,
        torch.float32,
    )
    return torch.softmax(scores, dim=-1), expanded_value


def apply_version_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    links,
    g,
    record=None,
    **kwargs,
):
    """Apply version substitution at the final answer row only."""
    att, expanded_value = _attention(
        module, query, key, value, attention_mask, **kwargs
    )
    transformed = version_sub(att[..., -1:, :], links, g=g, r=math.inf)
    if record is not None:
        for link in links:
            before_old = att[..., -1:, link["old"]].sum(-1).mean().item()
            before_new = att[..., -1:, link["new"]].sum(-1).mean().item()
            after_old = transformed[..., link["old"]].sum(-1).mean().item()
            after_new = transformed[..., link["new"]].sum(-1).mean().item()
            record.setdefault("old_before", []).append(before_old)
            record.setdefault("new_before", []).append(before_new)
            record.setdefault("other_before", []).append(
                1 - before_old - before_new
            )
            record.setdefault("old_after", []).append(after_old)
            record.setdefault("new_after", []).append(after_new)
            record.setdefault("other_after", []).append(
                1 - after_old - after_new
            )
    out = att.clone()
    out[..., -1:, :] = transformed
    output = (out @ expanded_value.float()).to(query.dtype)
    return output.transpose(1, 2).contiguous(), None


def generate_with_version(
    model,
    tokenizer,
    cache,
    prepared,
    links,
    g,
    max_new,
    eos,
    record=None,
    user_mask=None,
    record_user_mask=None,
    aggregate=False,
    switches=None,
):
    """Greedy decode with substitution applied at every answer position."""
    import copy

    cache = copy.deepcopy(cache)
    ids = []
    s16.CTX.update(
        sub_links=links,
        sub_g=float(g),
        sub_r=float("inf"),
        sub_switches=switches,
        sub_record=record,
        sub_user_mask=user_mask,
        sub_aggregate=aggregate,
        sub_record_user_mask=(
            user_mask if record_user_mask is None else record_user_mask
        ),
    )
    with torch.inference_mode():
        try:
            output = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=cache,
                use_cache=True,
            )
            for step in range(max_new):
                token = int(output.logits[0, -1].argmax().item())
                if token in eos:
                    break
                ids.append(token)
                if step + 1 >= max_new:
                    break
                output = model(
                    input_ids=torch.tensor(
                        [[token]], dtype=torch.long, device="cuda:0"
                    ),
                    past_key_values=cache,
                    use_cache=True,
                )
        finally:
            s16.CTX.update(
                sub_links=None,
                sub_g=1.0,
                sub_r=float("inf"),
                sub_switches=None,
                sub_record=None,
                sub_user_mask=None,
                sub_record_user_mask=None,
                sub_aggregate=False,
            )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def selection_report(settings, none, complexity):
    """Pick OURS under the frozen AU3-first rule."""
    eligible = []
    for name, counts in settings.items():
        keep_ok = counts["keep"]["old_rule_followed"] >= (
            none["keep"]["old_rule_followed"] - 0.05 * none["keep"]["n"]
        )
        hard_ok = counts["hardneg"]["old_rule_followed"] >= (
            none["hardneg"]["old_rule_followed"] - 0.10 * none["hardneg"]["n"]
        )
        counts["eligible"] = keep_ok and hard_ok
        if counts["eligible"]:
            eligible.append(name)
    if eligible:
        selected = max(
            eligible,
            key=lambda name: (
                settings[name]["target_total"],
                tuple(-value for value in complexity[name]),
            ),
        )
    else:
        selected = max(
            settings,
            key=lambda name: (
                settings[name]["keep"]["old_rule_followed"]
                - none["keep"]["old_rule_followed"]
                + settings[name]["hardneg"]["old_rule_followed"]
                - none["hardneg"]["old_rule_followed"],
                settings[name]["target_total"],
                tuple(-value for value in complexity[name]),
            ),
        )
    return {"settings": settings, "selected": selected}
