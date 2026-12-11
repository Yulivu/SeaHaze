"""Fail closed on unresolved generation markers in model input histories."""

from __future__ import annotations


def require_resolved_histories(items):
    """Check input messages without disclosing their contents or identities.

    This is only a placeholder check, not a source, semantic, or truth audit.
    Historical result readers should not call it merely to inspect old runs.
    """
    if not items:
        raise ValueError("empty model input histories")
    for item in items:
        messages = item.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("invalid model input history")
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError("invalid model input message")
            if "[[GENERATE_" in message["content"]:
                raise ValueError("unresolved generation placeholder in model input")
