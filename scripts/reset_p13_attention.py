"""Separate P13 attention adapter; delegates all non-P13 paths unchanged."""

from __future__ import annotations

import math
from contextlib import contextmanager

from scripts import s16_attention as s16
from scripts import s21_core, s22_link2
from seahaze.reset.p13_sa import salience_attention, spotlight_attention

NAME = "p13_sa_attention"
STATE = {"spec": None}


@contextmanager
def use_attention(spec):
    if STATE["spec"] is not None:
        raise RuntimeError("P13 attention context is already active")
    STATE["spec"] = spec
    try:
        yield
    finally:
        STATE["spec"] = None


def attention(module, query, key, value, attention_mask, **kwargs):
    import torch

    spec = STATE["spec"]
    layer = getattr(module, "layer_idx", s16.CTX["module_layer_ids"].get(id(module)))
    if spec is None or layer not in s16.CTX["full_layers"]:
        return s22_link2.sdpa_link2(module, query, key, value, attention_mask, **kwargs)
    if spec["kind"] == "sa" and (not spec["links"] or all(link["p"] == 0 for link in spec["links"])):
        return s22_link2.sdpa_link2(module, query, key, value, attention_mask, **kwargs)
    if spec["kind"] not in {"sa", "spotlight"}:
        raise ValueError("invalid P13 attention kind")
    occupied = ("sub_links", "bias", "head_bias", "capture_logit_spans", "vsteer_heads")
    if (any(s16.CTX.get(key) is not None for key in occupied) or s16.CTX.get("capture")
            or s16.CTX.get("vsteer_capture") or s22_link2.LK["on"] or s21_core.VS["on"] or s21_core.EX["on"]):
        raise ValueError("P13 attention cannot be combined with another intervention")
    if (query.shape[1] % key.shape[1] or key.shape[1] != value.shape[1]
            or query.shape[0] != 1 or query.shape[-1] != key.shape[-1]):
        raise ValueError("unsupported P13 attention layout")
    query_len, key_len = query.shape[-2], key.shape[-2]
    mask = s16._to_float_mask(attention_mask, query_len, key_len, query.device, query.dtype)
    if ((mask != 0) & (mask > -1e4)).any():
        raise ValueError("P13 requires a causal or padding mask without an attention bias")
    visible = mask[..., -1, :] > -1e4
    visible = visible.reshape(-1, key_len)
    if not torch.equal(visible, visible[0].expand_as(visible)):
        raise ValueError("P13 needs a shared visible-key mask")
    repeated = query.shape[1] // key.shape[1]
    keys = key.repeat_interleave(repeated, dim=1)
    values = value.repeat_interleave(repeated, dim=1)
    scaling = kwargs.get("scaling") or getattr(module, "scaling", 1.0 / math.sqrt(query.shape[-1]))
    scores = torch.matmul(query.float()[:, :, -1:, :], keys.float().transpose(-1, -2)) * scaling
    probabilities = torch.softmax(scores + mask.float()[:, :, -1:, :], dim=-1)

    def padded(value):
        result = torch.as_tensor(value, dtype=torch.bool, device=query.device)
        if result.ndim != 1 or result.numel() > key_len:
            raise ValueError("P13 prompt mask exceeds current keys")
        return torch.nn.functional.pad(result, (0, key_len - result.numel()))

    if spec["kind"] == "sa":
        links = [{"old": padded(link["old"]), "change": padded(link["change"]), "p": link["p"]}
                 for link in spec["links"]]
        result = salience_attention(probabilities, links, current=padded(spec["current"]),
                                    user=padded(spec["user"]), visible=visible[0], variant=spec["variant"],
                                    fixed_target=spec.get("fixed_target"))
    else:
        result = spotlight_attention(probabilities, padded(spec["change"]), spec["psi"])
    last = torch.matmul(result.to(values.dtype), values)
    if query_len > 1:
        normal = torch.nn.functional.scaled_dot_product_attention(
            query[:, :, :-1, :], keys, values, attn_mask=mask[:, :, :-1, :],
            dropout_p=0.0, scale=scaling, is_causal=False,
        )
        last = torch.cat((normal, last), dim=2)
    return last.transpose(1, 2).contiguous(), None


def register():
    from transformers import AttentionInterface

    AttentionInterface.register(NAME, attention)
    return NAME
