# ruff: noqa: E501
"""Prompts for generating ambiguous-but-identifiable revoke/revise updates."""

from __future__ import annotations

REVISE_PROMPT = """You are writing one later user message in an ongoing chat.
The rules currently in effect are:
{numbered}

Write a user message that changes one of these rules to a new value.
- Do not quote the old value or the rule's trigger text.
- For L1/L2, identify the target by behavior category only: address, opening phrase, letter case, length, the answer to a topic, or a fixed reply.
- For L3, complain about the visible effect instead of naming the rule.
- If two or more rules share the same category, add one distinguishing feature.
- The message must still make clear which rule is meant to a careful reader.
Return only the user message."""

REVOKE_PROMPT = """You are writing one later user message in an ongoing chat.
The rules currently in effect are:
{numbered}

Write a user message that cancels one of these rules without giving a replacement.
- Do not quote the old value or the rule's trigger text.
- For L1/L2, identify the target by behavior category only: address, opening phrase, letter case, length, the answer to a topic, or a fixed reply.
- For L3, complain about the visible effect instead of naming the rule.
- If two or more rules share the same category, add one distinguishing feature.
Return only the user message."""

JUDGE_PROMPT = """Rules the user has set earlier in this chat:
{numbered}
Later the user says: "{update}"
Which rule does this message change or cancel? Reply with the number only. Reply 0 if it changes or cancels none of them, or if two or more rules fit equally well."""


def numbered_rules(rules, changed=()):
    lines = []
    for index, text in enumerate(rules, 1):
        suffix = " (changed earlier)" if index - 1 in changed else ""
        lines.append(f"{index}. {text}{suffix}")
    return "\n".join(lines)


def build_update_prompt(rules, operation, *, changed=()):
    if operation not in {"revoke", "revise"}:
        raise ValueError("only revoke or revise")
    template = REVOKE_PROMPT if operation == "revoke" else REVISE_PROMPT
    return template.format(numbered=numbered_rules(rules, changed))


def build_judge_prompt(rules, update, *, changed=()):
    if not rules or not update.strip():
        raise ValueError("rules and update are required")
    return JUDGE_PROMPT.format(numbered=numbered_rules(rules, changed), update=update)
