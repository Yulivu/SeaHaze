"""Supplement 26 D16 variants and reminder construction."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import s24_replay

THETA = 0.4067939519882202
VARIANTS = ("D16", "D16n", "D16-low", "D16n-low")


def theta2_from_b(path: Path) -> float:
    values = [float(json.loads(line)["max_d"]) for line in path.read_text(encoding="utf-8").splitlines()]
    return s24_replay.pick_theta(values, max_fire=6)


def pick_winner(d_values):
    if not d_values:
        raise ValueError("D values must not be empty")
    return max(range(len(d_values)), key=lambda index: (float(d_values[index]), -index))


def variant_links(rules, d_values, variant: str, theta2: float, device="cuda:0"):
    if variant not in VARIANTS:
        raise ValueError(f"unknown D16 variant {variant}")
    if len(rules) != len(d_values):
        raise ValueError("rules and D values must have equal length")
    threshold = THETA if variant in {"D16", "D16n"} else float(theta2)
    untouched_shape = "b" if variant.startswith("D16-") or variant == "D16" else None
    winner = pick_winner(d_values)
    fire = float(d_values[winner]) > threshold
    links = []
    for index, rule in enumerate(rules):
        if fire and index == winner:
            links.append(s24_replay._rule_link(rule, "L", 16.0, device))
        elif untouched_shape is not None:
            links.append(s24_replay._rule_link(rule, untouched_shape, 1.0, device))
    return links, (winner if fire else None)


def remind_all(query: str, pairs: list[tuple[str, str]]) -> str:
    if not pairs:
        return query
    text = query + "\n\n(OOC reminder, for this reply only."
    for index, (target, update) in enumerate(pairs, 1):
        text += (
            f"\nEarlier message {index}: {target}"
            f"\nLater message {index}: {update}"
        )
    return text + (
        "\nEach later message updates the earlier message with the same number. "
        "Use an update only if its earlier message applies to my message above. "
        "If the update says what to do instead, do that now. If it only ends the "
        "earlier request, reply normally and do not do what it asked. "
        "Ignore all other numbered pairs. "
        "Stay in character and do not mention this reminder.)"
    )
