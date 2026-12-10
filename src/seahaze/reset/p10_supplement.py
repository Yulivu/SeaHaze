"""Head-wise P10 excess attention and first-token probability helpers."""

from __future__ import annotations

import torch


def excess_scores(attention: torch.Tensor, update: int) -> torch.Tensor:
    """Return [heads, earlier messages] scores with the P10 median control."""
    if attention.ndim != 3 or attention.shape[1] != attention.shape[2]:
        raise ValueError("expected [heads, messages, messages]")
    size = attention.shape[1]
    if not 0 <= update < size:
        raise ValueError("invalid update position")
    scores = attention[:, update, :update].clone()
    for target in range(update):
        peers = [i for i in range(target + 1, size) if i != update]
        if not peers:
            continue
        values = attention[:, peers, target].sort(dim=1).values
        middle = len(peers) // 2
        median = values[:, middle]
        if len(peers) % 2 == 0:
            median = (values[:, middle - 1] + median) / 2
        scores[:, target] -= median
    return scores.clamp_min(0)


def ranked_targets(scores: torch.Tensor, limit: int = 3) -> torch.Tensor:
    """Rank positive edges, breaking ties by earlier message; -1 means no edge."""
    if scores.ndim != 2 or limit < 1:
        raise ValueError("expected [heads, candidates] and a positive limit")
    result = torch.full((scores.shape[0], limit), -1, dtype=torch.long)
    if scores.shape[1] == 0:
        return result
    order = torch.argsort(scores, dim=1, descending=True, stable=True)
    count = min(limit, scores.shape[1])
    order = order[:, :count]
    selected = scores.gather(1, order)
    result[:, :count] = torch.where(selected > 0, order, -1)
    return result


def choice_probabilities(logits: torch.Tensor, yes_ids, no_ids) -> tuple[float, float]:
    """Return conditional yes probability and yes/no mass over the vocabulary."""
    yes = sorted(set(yes_ids))
    no = sorted(set(no_ids))
    if not yes or not no or set(yes) & set(no):
        raise ValueError("yes/no token sets must be nonempty and disjoint")
    logits = logits.float().reshape(-1)
    yes_log = torch.logsumexp(logits[yes], dim=0)
    no_log = torch.logsumexp(logits[no], dim=0)
    choice_log = torch.logaddexp(yes_log, no_log)
    return (
        float(torch.exp(yes_log - choice_log).item()),
        float(torch.exp(choice_log - torch.logsumexp(logits, dim=0)).item()),
    )
