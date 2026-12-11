"""Choose update-generation prompts only from the matching focus event."""

from __future__ import annotations

from seahaze.reset.updates import PLACEHOLDER_RE, update_prompt


def generation_key(item, placeholder):
    return str(item.get("history_id") or item["base_id"]), placeholder


def focus_representatives(items):
    """Reject absent or conflicting focus events rather than guessing metadata."""
    needed = set()
    representatives = {}
    for item in items:
        messages = item["messages"]
        for message in messages:
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("update message content is not text")
            for placeholder in PLACEHOLDER_RE.findall(content):
                if content != placeholder:
                    raise ValueError("embedded update placeholder")
                needed.add(generation_key(item, placeholder))
        index = item.get("positions", {}).get("update_message_index")
        if type(index) is not int or not 0 <= index < len(messages):
            continue
        placeholder = messages[index]["content"]
        if not PLACEHOLDER_RE.fullmatch(placeholder) or item.get("operation") == "control":
            continue
        setting = item.get("setting", {})
        if (messages[index].get("role") != "user" or setting.get("operation") != item.get("operation")
                or setting.get("reset_type") != item.get("reset_type")
                or setting.get("ambiguity") != item.get("ambiguity")):
            raise ValueError("update focus metadata mismatch")
        positions = item.get("event_positions")
        matched = [event for event in positions or [] if event.get("setting_id") == setting.get("setting_id")]
        if (len(matched) != 1 or matched[0].get("update_message_index") != index
                or matched[0].get("setting_message_index") != item["positions"].get("setting_message_index")):
            raise ValueError("update focus event position mismatch")
        key = generation_key(item, placeholder)
        prompt = update_prompt(item)
        if key in representatives and representatives[key]["prompt"] != prompt:
            raise ValueError("conflicting update focus prompts")
        representatives.setdefault(key, {"item": item, "prompt": prompt})
    if set(representatives) != needed:
        raise ValueError("missing update placeholder focus representative")
    return representatives
