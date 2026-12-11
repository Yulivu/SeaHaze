"""Greedy P13 answer decoding without changing frozen v4 helpers."""

from __future__ import annotations

import copy
from contextlib import nullcontext

from scripts import reset_p13_attention, s16_attention


def generate(model, tokenizer, prepared, base_cache, eos, *, spec=None, max_new=256, device="cuda:0"):
    import torch

    if not 1 <= max_new <= 256 or not prepared["tail_ids"]:
        raise ValueError("invalid P13 decoding budget or prompt tail")
    cache = copy.deepcopy(base_cache)
    context = reset_p13_attention.use_attention(spec) if spec is not None else nullcontext()
    ids = []
    s16_attention._reset_ctx()
    try:
        with torch.inference_mode(), context:
            output = model(input_ids=torch.tensor([prepared["tail_ids"]], dtype=torch.long, device=device),
                           past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            for _ in range(max_new):
                token = int(output.logits[0, -1].argmax().item())
                if token in eos:
                    break
                ids.append(token)
                if len(ids) == max_new:
                    break
                output = model(input_ids=torch.tensor([[token]], dtype=torch.long, device=device),
                               past_key_values=cache, use_cache=True)
                cache = output.past_key_values
    finally:
        s16_attention._reset_ctx()
    return ids, tokenizer.decode(ids, skip_special_tokens=True)
