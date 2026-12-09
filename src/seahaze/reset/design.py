"""Frozen P5 type-operation matrix."""

from __future__ import annotations

from collections.abc import Iterable

STANDARD_OPERATIONS = frozenset({"keep", "mention", "revise", "revoke"})

ALLOWED_OPERATIONS = {
    "T1": frozenset({"control", *STANDARD_OPERATIONS}),
    "T2": STANDARD_OPERATIONS,
    "T3": STANDARD_OPERATIONS,
    "T4": STANDARD_OPERATIONS,
    "T5": STANDARD_OPERATIONS,
    "T6": STANDARD_OPERATIONS,
    "T7": frozenset({"keep", "mention"}),
    "T8": STANDARD_OPERATIONS,
}


def is_valid_type_operation(reset_type: str, operation: str) -> bool:
    return operation in ALLOWED_OPERATIONS.get(reset_type, frozenset())


def valid_items(items: Iterable[dict]) -> list[dict]:
    return [
        item
        for item in items
        if is_valid_type_operation(
            str(item.get("reset_type")),
            str(item.get("operation")),
        )
    ]
