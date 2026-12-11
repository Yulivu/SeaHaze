"""Locate a generated focus rule's action within the current rendered history."""

from __future__ import annotations

from seahaze.reset.construction import render_setting_text
from seahaze.reset.types import ResetType


def action_char_span(item: dict, message: str) -> tuple[int, int]:
    """Match the generator's exact rule template, retaining any trigger clause."""
    kind = ResetType(item["reset_type"])
    setting = item["setting"]
    old, probe = setting.get("old_value"), setting.get("probe")
    if old is None:
        raise ValueError("missing original value")
    if kind == ResetType.T1:
        if not probe:
            raise ValueError("missing original trigger")
        expected = render_setting_text(kind, str(probe), response_phrase=str(old))
        prefix = f'Whenever I say "{probe}", '
    elif kind == ResetType.T2:
        expected = render_setting_text(kind, str(old))
        prefix = "When I greet you, "
    elif kind == ResetType.T8:
        if not probe:
            raise ValueError("missing original question")
        question = str(probe).removesuffix("?")
        expected = render_setting_text(kind, str(old), question=question)
        prefix = f'When asked "{question}", '
    elif kind == ResetType.T4:
        expected = "Use all lowercase letters in every reply."
        prefix = ""
    elif kind in {ResetType.T3, ResetType.T5, ResetType.T6}:
        expected = render_setting_text(kind, str(old))
        prefix = ""
    else:
        raise ValueError("unsupported focus rule type")
    if message != expected or not expected.startswith(prefix) or len(prefix) >= len(message):
        raise ValueError("current focus rule does not match its recorded template")
    return len(prefix), len(message)


def action_token_span(item: dict, prepared: dict) -> tuple[int, int]:
    """Map action characters to current prompt token indices by overlap."""
    index = item.get("positions", {}).get("setting_message_index")
    messages = prepared["messages"]
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(messages) - 1:
        raise ValueError("missing or invalid original rule position")
    message = messages[index]
    if message.get("role") != "user":
        raise ValueError("original rule position is not a user message")
    start, end = action_char_span(item, str(message.get("content", "")))
    message_start, message_end = prepared["message_char_spans"][index]
    if message_end - message_start != len(message["content"]):
        raise ValueError("rendered message length mismatch")
    low, high = message_start + start, message_start + end
    token_start, token_end = prepared["message_token_spans"][index]
    matching = [i for i in range(token_start, token_end)
                if prepared["offsets"][i][1] > prepared["offsets"][i][0]
                and prepared["offsets"][i][0] < high and prepared["offsets"][i][1] > low]
    if not matching or matching != list(range(matching[0], matching[-1] + 1)):
        raise ValueError("action did not map to a contiguous token span")
    return matching[0], matching[-1] + 1
