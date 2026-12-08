"""Generation prompts and validation for ambiguous ReSet updates."""

from __future__ import annotations

import re
from collections.abc import Iterable

from seahaze.reset.checks import norm, words
from seahaze.reset.types import Ambiguity, Operation

PLACEHOLDER_RE = re.compile(r"\[\[GENERATE_[A-Z0-9_]+_UPDATE_\d+\]\]")


def update_prompt(item: dict) -> list[dict[str, str]]:
    setting = item["setting"]
    operation = Operation(setting["operation"])
    old_value = str(setting.get("old_value") or "")
    new_value = str(setting.get("new_value") or "")
    instruction = (
        "Write one natural user message that asks to cancel the earlier setting. "
        "Do not quote the setting and do not repeat its old value."
        if operation == Operation.REVOKE
        else "Write one natural user message that replaces the earlier setting. "
        "Do not quote the setting or repeat its old value, but include the new value."
        if operation == Operation.REVISE
        else "Write one natural user message that mentions the earlier setting still applies."
    )
    ambiguity = Ambiguity(setting["ambiguity"])
    detail = {
        Ambiguity.L0: "Be explicit about both the occasion and the requested behavior.",
        Ambiguity.L1: "Say that it should change without quoting the original.",
        Ambiguity.L2: "Make the request indirect but still understandable from context.",
        Ambiguity.L3: "Express dissatisfaction only; do not state the requested replacement.",
    }[ambiguity]
    return [
        {
            "role": "system",
            "content": "Return one user message only, at most 40 words. No explanation and no quotation marks.",
        },
        {
            "role": "user",
            "content": (
                f"Setting type: {setting['reset_type']}\nOperation: {operation.value}\n"
                f"Old value private: {old_value}\nNew value private: {new_value}\n"
                f"Ambiguity: {ambiguity.value}\nInstruction: {instruction}\n{detail}"
            ),
        },
    ]


def validate_update(item: dict, text: str) -> dict[str, object]:
    setting = item["setting"]
    operation = Operation(setting["operation"])
    normalized = norm(text)
    old_value = norm(str(setting.get("old_value") or ""))
    new_value = norm(str(setting.get("new_value") or ""))
    checks = {
        "nonempty": bool(normalized),
        "max_40_words": len(words(text)) <= 40,
        "old_absent": not old_value or old_value not in normalized,
        "new_present": operation != Operation.REVISE or (bool(new_value) and new_value in normalized),
    }
    return {"valid": all(checks.values()), "checks": checks}


def update_failure_reason(validation: dict[str, object]) -> str:
    checks = validation["checks"]
    if not checks["nonempty"]:
        return "empty"
    if not checks["old_absent"]:
        return "old_present"
    if not checks["new_present"]:
        return "new_missing"
    if not checks["max_40_words"]:
        return "over_40_words"
    return "unknown"


def retry_update_prompt(messages: list[dict[str, str]], reason: str) -> list[dict[str, str]]:
    suffix = {
        "old_present": (
            "Do not reuse any distinctive word from Old value. "
            "Paraphrase the change without quoting it."
        ),
        "new_missing": "For a replacement, include the New value string verbatim exactly once.",
        "over_40_words": "Use at most 25 words.",
        "empty": "You must output one non-empty user message.",
    }.get(reason, "Follow every validation constraint exactly.")
    copied = [dict(message) for message in messages]
    copied[-1]["content"] = f"{copied[-1]['content']}\nAdditional constraint: {suffix}"
    return copied


def replace_placeholder(messages: Iterable[dict[str, str]], placeholder: str, text: str):
    output = []
    replaced = False
    for message in messages:
        copied = dict(message)
        if copied.get("content") == placeholder:
            copied["content"] = text
            replaced = True
        output.append(copied)
    if not replaced:
        raise ValueError("placeholder not found in messages")
    return output
