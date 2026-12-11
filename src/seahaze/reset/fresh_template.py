"""Verify and render fresh model inputs without disclosing their content.

The returned string is the prompt to send directly to the model backend;
rerendering the messages afterward would bypass this check.
"""

from __future__ import annotations

import copy
import re
import uuid

from seahaze.reset.fresh_assembly import assemble_fresh_history

_TEMPLATE_SLOT = re.compile(
    r"\[\[\s*GENERATE|\{\{[^{}\n]*\}\}|\{[A-Za-z_][A-Za-z0-9_. -]*\}|"
    r"<\s*(?:user|char|character|bot|name)\s*>",
    re.IGNORECASE,
)
_CHECKED_FIELDS = ("messages", "event_positions", "truth_events", "source_message_indices",
                   "probe_message_index", "generation_complete")


def template_matches(rendered, control, messages, canaries):
    """Match the template and all message interiors, tolerating edge whitespace only."""
    if not isinstance(rendered, str) or not isinstance(control, str):
        return False
    cursor, parts = 0, []
    for marker, message in zip(canaries, messages, strict=True):
        if marker in rendered or control.count(marker) != 1:
            return False
        index = control.find(marker, cursor)
        if index < 0:
            return False
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return False
        parts.extend((re.escape(control[cursor:index]), r"\s*", re.escape(content.strip()), r"\s*"))
        cursor = index + len(marker)
    parts.append(re.escape(control[cursor:]))
    return re.fullmatch("".join(parts), rendered) is not None


def render_checked_fresh_prompt(*, tokenizer, assembled, source_messages, events, event_results, probe):
    """Reconstruct, validate and render the exact prompt, with thinking disabled.

    The canary render verifies message order and content, except edge whitespace.
    This is not a semantic-judge, split-provenance, or evaluation gate.
    """
    expected = assemble_fresh_history(source_messages=source_messages, events=events,
                                      event_results=event_results, probe=probe)
    if (not isinstance(assembled, dict)
            or any(field not in assembled or assembled[field] != expected[field] for field in _CHECKED_FIELDS)):
        raise ValueError("fresh history does not match its source, events, or truth")
    messages = expected["messages"]
    kwargs = {"tokenize": False, "add_generation_prompt": True,
              "enable_thinking": False, "preserve_thinking": False}
    canaries = [f"FRESHINPUT{uuid.uuid4().hex}END" for _ in messages]
    canary_messages = [{"role": message["role"], "content": marker}
                       for message, marker in zip(messages, canaries, strict=True)]
    try:
        rendered = tokenizer.apply_chat_template(copy.deepcopy(messages), **kwargs)
        canary_rendered = tokenizer.apply_chat_template(canary_messages, **kwargs)
    except Exception:
        raise ValueError("fresh chat template failed") from None
    if not isinstance(rendered, str) or not isinstance(canary_rendered, str):
        raise ValueError("fresh chat template did not return text")
    if _TEMPLATE_SLOT.search(rendered):
        raise ValueError("fresh chat template produced an unresolved placeholder")
    if not template_matches(rendered, canary_rendered, messages, canaries):
        raise ValueError("fresh chat template changed message content or structure")
    return rendered
