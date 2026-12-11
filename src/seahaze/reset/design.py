"""Versioned type-operation matrices for historical P5 and current P7."""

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

# Keep the P5 matrix above unchanged so historical P5/P10 runs remain
# reproducible. P7 explicitly supersedes it for newly constructed/scored data.
P7_ALLOWED_OPERATIONS = {
    "T1": frozenset({"control", *STANDARD_OPERATIONS}),
    "T2": STANDARD_OPERATIONS,
    "T3": STANDARD_OPERATIONS,
    "T4": frozenset({"keep", "revoke", "mention"}),
    "T5": STANDARD_OPERATIONS,
    "T6": frozenset({"keep", "revoke", "mention"}),
    "T8": STANDARD_OPERATIONS,
}


def is_valid_type_operation(reset_type: str, operation: str) -> bool:
    return operation in ALLOWED_OPERATIONS.get(reset_type, frozenset())


def is_valid_p7_type_operation(reset_type: str, operation: str) -> bool:
    return operation in P7_ALLOWED_OPERATIONS.get(reset_type, frozenset())


def p7_design_valid(row: dict) -> bool:
    """Compute validity and reject a stale or inconsistent stored annotation."""
    valid = is_valid_p7_type_operation(str(row.get("reset_type")), str(row.get("operation")))
    if "design_valid" in row and row["design_valid"] not in (valid, int(valid)):
        raise ValueError("stored design_valid disagrees with P7 matrix")
    return valid


def filter_p7_rows(rows: Iterable[dict], *, include_invalid: bool = False) -> list[dict]:
    """Annotate all inputs; include invalid rows only when explicitly requested."""
    result = []
    for row in rows:
        valid = p7_design_valid(row)
        if valid or include_invalid:
            result.append({**row, "design_valid": int(valid)})
    return result


def valid_items(items: Iterable[dict]) -> list[dict]:
    return [
        item
        for item in items
        if is_valid_type_operation(
            str(item.get("reset_type")),
            str(item.get("operation")),
        )
    ]
