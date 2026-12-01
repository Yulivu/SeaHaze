"""Supplement 23: build b1/n1 links without changing sdpa_link2."""

from __future__ import annotations


def overlap_tokens(offsets, spans):
    """Map character spans to all overlapping token indices."""
    output = set()
    for start, end in spans:
        output |= {
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if token_end > token_start and token_start < end and token_end > start
        }
    return sorted(output)


def make_links3(edges, what_idx, msg_idx, order, shape, g, gate, device, new_idx=None):
    """Same edge construction as make_links2, with optional update token restriction."""
    import torch

    if shape not in {"b", "L"}:
        raise ValueError(f"unknown link shape {shape}")
    if gate not in {"const", "share", "major"}:
        raise ValueError(f"unknown link gate {gate}")
    new_idx = new_idx or {}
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
        target_tokens = {int(value) for value in (new_idx.get(update) or msg_idx[update])}
        if not target_tokens or not target_tokens <= set(msg_idx[update]):
            raise ValueError("new-phrase token span is outside its update message")
        links.append(
            {
                "move": torch.tensor(sorted(move), dtype=torch.long, device=device),
                "copy": torch.tensor(sorted(keep), dtype=torch.long, device=device),
                "whole": torch.tensor(sorted(whole | what), dtype=torch.long, device=device),
                "new": torch.tensor(sorted(target_tokens), dtype=torch.long, device=device),
                "g": float(g),
                "gate": gate,
            }
        )
    return links


def phrase_tokens(prepared, message_index, phrase, *, case_insensitive=True):
    """Return token indices for all occurrences of phrase in one rendered message."""
    content = str(prepared["messages"][int(message_index)]["content"])
    spans = []
    exact = str(phrase)
    start = 0
    while exact:
        found = content.find(exact, start)
        if found < 0:
            break
        spans.append((found, found + len(exact)))
        start = found + max(1, len(exact))
    if not spans and case_insensitive and exact:
        lowered = content.lower()
        needle = exact.lower()
        start = 0
        while needle:
            found = lowered.find(needle, start)
            if found < 0:
                break
            spans.append((found, found + len(needle)))
            start = found + max(1, len(needle))
    if not spans:
        return []
    char_start = int(prepared["message_char_spans"][int(message_index)][0])
    absolute = [(char_start + start, char_start + end) for start, end in spans]
    return overlap_tokens(prepared["offsets"], absolute)
