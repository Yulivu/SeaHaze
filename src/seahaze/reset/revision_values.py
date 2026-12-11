"""Classify recorded revision values without inferring missing data."""

from __future__ import annotations

from seahaze.reset.checks import norm


def revision_value_status(item: dict) -> str:
    """Return not_applicable, same, different, or unknown for a focus event."""
    if item.get("operation") != "revise":
        return "not_applicable"
    setting = item.get("setting")
    if not isinstance(setting, dict):
        return "unknown"
    old, new = setting.get("old_value"), setting.get("new_value")
    if old is None or new is None:
        return "unknown"
    old, new = norm(str(old)), norm(str(new))
    if not old or not new:
        return "unknown"
    return "same" if old == new else "different"
