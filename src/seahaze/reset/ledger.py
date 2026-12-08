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


def build_ledger(
    provider: TextProvider,
    messages: list[dict[str, str]],
    *,
    tolerate_errors: bool = False,
) -> dict[str, Any]:
    ledger: list[str] = []
    calls = 0
    input_tokens = 0
    output_tokens = 0
    failures = 0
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
        try:
            update = parse_ledger_update(result.text)
        except (ValueError, TypeError, json.JSONDecodeError):
            if not tolerate_errors:
                raise
            failures += 1
            continue
        ledger = apply_ledger_update(update)
    return {
        "ledger": ledger,
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "failures": failures,
    }


def build_ledgers_batched(
    provider: Any,
    histories: dict[str, list[dict[str, str]]],
    *,
    max_new_tokens: int = 192,
) -> dict[str, dict[str, Any]]:
    """Build independent ledgers in parallel while preserving per-item order."""
    states = {}
    for item_id, messages in histories.items():
        user_messages = [
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "user"
        ]
        states[item_id] = {
            "messages": user_messages,
            "index": 0,
            "ledger": [],
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "failures": 0,
        }
    while True:
        active = [
            (item_id, state)
            for item_id, state in sorted(states.items())
            if state["index"] < len(state["messages"])
        ]
        if not active:
            break
        jobs = [
            {
                "item_id": item_id,
                "messages": ledger_prompt(
                    state["ledger"],
                    state["messages"][state["index"]],
                ),
            }
            for item_id, state in active
        ]
        results = provider.generate(jobs, max_new_tokens=max_new_tokens)
        for (_item_id, state), result in zip(active, results, strict=True):
            state["calls"] += 1
            state["input_tokens"] += result.input_tokens
            state["output_tokens"] += result.output_tokens
            try:
                update = parse_ledger_update(result.text)
                state["ledger"] = apply_ledger_update(update)
            except (ValueError, TypeError, json.JSONDecodeError):
                state["failures"] += 1
            state["index"] += 1
    return {
        item_id: {
            "ledger": state["ledger"],
            "calls": state["calls"],
            "input_tokens": state["input_tokens"],
            "output_tokens": state["output_tokens"],
            "failures": state["failures"],
        }
        for item_id, state in states.items()
    }


def ledger_messages(messages: list[dict[str, str]], ledger: list[str]) -> list[dict[str, str]]:
    content = "These are the user's currently active standing settings:\n" + "\n".join(
        f"- {item}" for item in ledger
    )
    copied = [dict(message) for message in messages]
    if copied and copied[0].get("role") == "system":
        copied[0]["content"] = f"{content}\n\n{copied[0].get('content', '')}".strip()
        return copied
    return [{"role": "system", "content": content}, *copied]
