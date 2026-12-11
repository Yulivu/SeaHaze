"""P7 update generation helpers with per-event placeholder provenance."""

from __future__ import annotations

import re

from seahaze.reset.updates import (
    PLACEHOLDER_RE,
    retry_update_prompt,
    update_failure_reason,
    update_prompt,
    validate_update,
)

_PLACEHOLDER = re.compile(r"\[\[GENERATE_(L[0-3])_UPDATE_(\d+)\]\]")


def update_requests(item: dict) -> dict[str, dict]:
    """Map each placeholder to its own event, never the current focus item."""
    events = item.get("p7_history_settings")
    if not isinstance(events, list) or len(events) != item.get("r_count"):
        raise ValueError("missing P7 event metadata")
    found = {placeholder for message in item["messages"]
             for placeholder in PLACEHOLDER_RE.findall(str(message.get("content", "")))}
    requests = {}
    for placeholder in sorted(found):
        match = _PLACEHOLDER.fullmatch(placeholder)
        if not match:
            raise ValueError("invalid P7 placeholder")
        ambiguity, index_text = match.groups()
        index = int(index_text)
        if index >= len(events):
            raise ValueError("P7 placeholder event index out of range")
        event = events[index]
        if (event.get("setting_id") != f"s{index}" or event.get("ambiguity") != ambiguity
                or event.get("operation") not in {"revoke", "revise", "mention"}):
            raise ValueError("P7 placeholder and event metadata disagree")
        setting = {key: event[key] for key in ("reset_type", "operation", "ambiguity", "old_value", "new_value")}
        requests[placeholder] = {"setting": setting}
    return requests


def retry_prompt(item: dict, reason: str, *, old_only_retry: bool = False, prior_text: str | None = None):
    prompt = update_prompt(item)
    if old_only_retry:
        if reason != "old_present" or not prior_text:
            raise ValueError("old-value-only retry requires old-present failure")
        prompt[-1]["content"] += (
            "\nRewrite the message without the old value. Preserve the requested operation and new value; "
            f"return only the rewritten user message.\nMessage to rewrite:\n{prior_text}"
        )
        return prompt
    return retry_update_prompt(prompt, reason)


def generate_update(provider, item: dict, *, max_attempts: int = 10, seed: int = 20261207):
    """Use P3 validation plus one extra rewrite for persistent old-value residue.

    Returns all attempts, including failed private responses, to be retained by
    the calling run. This helper does not write or start a model by itself.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    config = getattr(provider, "config", None)
    if not config or (getattr(config, "chat_template_kwargs", None) or {}).get("enable_thinking") is not False:
        raise ValueError("P7 update generation requires thinking disabled")
    attempts = []
    reason = None
    previous = None
    for index in range(max_attempts + 1):
        extra = index == max_attempts
        if extra and reason != "old_present":
            break
        prompt = (update_prompt(item) if reason is None else
                  retry_prompt(item, reason, old_only_retry=extra, prior_text=previous))
        results = provider.generate([{"item_id": "p7-update", "messages": prompt}],
                                    max_new_tokens=64, seed=seed + index)
        if len(results) != 1 or results[0].output_tokens > 64:
            raise ValueError("P7 update generation returned invalid coverage or token count")
        text = results[0].text.strip()
        validation = validate_update(item, text)
        reason = None if validation["valid"] else update_failure_reason(validation)
        attempts.append({"text_private": text, "valid": validation["valid"], "failure_reason": reason,
                         "thinking_disabled": True, "extra_old_value_retry": extra})
        if reason is None:
            return {"text_private": text, "attempts_private": attempts, "success": True}
        previous = text
    return {"text_private": None, "attempts_private": attempts, "success": False}
