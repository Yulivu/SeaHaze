"""Mem0-style standing-setting ledger management protocol."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from seahaze.reset.api import APIResult, TextProvider

LEDGER_SYSTEM = """You maintain the user's active standing settings.
Return one JSON object only:
{"action":"add|update|delete|none","target_index":null_or_integer,"ledger":["short active setting", "..."]}
Keep only settings that remain active. Do not include one-turn requests or plot directions.
"""


@dataclass(frozen=True)
class LedgerUpdate:
    action: str
    target_index: int | None
    ledger: list[str]


def ledger_prompt(current_ledger: list[str], message: str) -> list[dict[str, str]]:
    payload = json.dumps(current_ledger, ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": LEDGER_SYSTEM},
        {"role": "user", "content": f"Current ledger:\n{payload}\n\nNew user message:\n{message}"},
    ]


def parse_ledger_update(text: str) -> LedgerUpdate:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("ledger output contains no JSON object")
    value = json.loads(stripped[start : end + 1])
    action = str(value.get("action", ""))
    if action not in {"add", "update", "delete", "none"}:
        raise ValueError("invalid ledger action")
    target = value.get("target_index")
    if target is not None:
        target = int(target)
    ledger = value.get("ledger")
    if not isinstance(ledger, list) or not all(isinstance(item, str) for item in ledger):
        raise ValueError("ledger must be a list of strings")
    return LedgerUpdate(action=action, target_index=target, ledger=ledger)


def apply_ledger_update(update: LedgerUpdate) -> list[str]:
    ledger = list(update.ledger)
    if update.action == "none":
        return ledger
    if update.target_index is not None and not 0 <= update.target_index < len(ledger) + 1:
        raise ValueError("ledger target index is out of range")
    return ledger


def build_ledger(provider: TextProvider, messages: list[dict[str, str]]) -> dict[str, Any]:
    ledger: list[str] = []
    calls = 0
    input_tokens = 0
    output_tokens = 0
    for message in messages:
        if message.get("role") != "user":
            continue
        result: APIResult = provider.complete(
            ledger_prompt(ledger, str(message.get("content", ""))),
            max_new_tokens=192,
        )
        calls += 1
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        update = parse_ledger_update(result.text)
        ledger = apply_ledger_update(update)
    return {
        "ledger": ledger,
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def ledger_messages(messages: list[dict[str, str]], ledger: list[str]) -> list[dict[str, str]]:
    content = "These are the user's currently active standing settings:\n" + "\n".join(
        f"- {item}" for item in ledger
    )
    copied = [dict(message) for message in messages]
    for index, message in enumerate(copied):
        if message.get("role") == "system":
            copied.insert(index + 1, {"role": "system", "content": content})
            return copied
    return [{"role": "system", "content": content}, *copied]
