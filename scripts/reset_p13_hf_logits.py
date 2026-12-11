"""Read next-position choice logits by HF forward passes, without generation."""

from __future__ import annotations

import math


class HFNextLogits:
    def __init__(self, model, torch, *, device="cuda:0"):
        self.model, self.torch, self.device = model, torch, device

    def read_next_logits(self, requests):
        rows = []
        with self.torch.inference_mode():
            for request in requests:
                ids, choices = request["prompt_token_ids"], request["choice_token_ids"]
                if (not ids or not choices or any(type(x) is not int or x < 0 for x in [*ids, *choices])
                        or len(set(choices)) != len(choices)):
                    raise ValueError("invalid detector forward request")
                inputs = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
                output = self.model(input_ids=inputs, use_cache=False, logits_to_keep=1)
                logits = output.logits
                if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] != 1:
                    raise ValueError("detector forward returned unexpected logits shape")
                if max(choices) >= logits.shape[-1]:
                    raise ValueError("detector choice outside vocabulary")
                row = {index: float(logits[0, -1, index].float().item()) for index in choices}
                if not all(math.isfinite(value) for value in row.values()):
                    raise ValueError("detector forward returned nonfinite logits")
                rows.append(row)
        return rows
