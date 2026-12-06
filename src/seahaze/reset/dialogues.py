"""Dialogue eligibility and history-length bucket helpers."""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable

ADULT_RE = re.compile(
    r"\b(?:nsfw|explicit sexual|sexual content|erotic|smut|porn|adult content)\b",
    flags=re.IGNORECASE,
)


def median_length(values: Iterable[str]) -> float:
    lengths = [len(value) for value in values]
    return float(statistics.median(lengths)) if lengths else 0.0


def non_ascii_ratio(text: str) -> float:
    return sum(ord(char) > 127 for char in text) / max(1, len(text))


def history_bucket(tokens: int) -> str:
    if tokens <= 8_000:
        return "8K"
    if tokens <= 16_000:
        return "16K"
    return "32K"


def dialogue_eligible(
    *,
    message_count: int,
    rendered_tokens: int,
    non_ascii_fraction: float,
    assistant_median: float,
    user_median: float,
    minors: bool,
    adult: bool,
    minimum_messages: int = 30,
    minimum_tokens: int = 3_000,
    maximum_tokens: int = 32_000,
) -> bool:
    return (
        message_count >= minimum_messages
        and minimum_tokens <= rendered_tokens <= maximum_tokens
        and non_ascii_fraction < 0.05
        and assistant_median >= 80
        and user_median >= 20
        and not minors
        and not adult
    )
