"""Phrase-table loading, structural checks, and PIPPA leakage audit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from seahaze.reset.checks import norm
from seahaze.reset.types import ResetType

MINIMUM_COUNTS = {
    ResetType.T1: 60,
    ResetType.T2: 40,
    ResetType.T3: 30,
    ResetType.T5: 3,
    ResetType.T6: 1,
    ResetType.T7: 40,
    ResetType.T8: 40,
}


@dataclass(frozen=True)
class PhraseIssue:
    kind: str
    entry: str
    detail: str


def load_phrase_table(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _entries(table: dict[str, Any], reset_type: ResetType) -> list[str]:
    value = table.get(reset_type.value, [])
    if not isinstance(value, list):
        raise ValueError(f"{reset_type.value} must contain a list")
    entries: list[str] = []
    for item in value:
        if isinstance(item, str):
            entries.append(item)
        elif reset_type == ResetType.T6 and isinstance(item, int):
            entries.append(str(item))
        elif isinstance(item, dict):
            if reset_type == ResetType.T1:
                entries.extend([str(item["trigger"]), str(item["response"])])
            elif reset_type == ResetType.T8:
                entries.append(str(item["value"]))
            else:
                raise ValueError(f"object entries are unsupported for {reset_type.value}")
        else:
            raise ValueError(f"invalid phrase entry for {reset_type.value}: {type(item).__name__}")
    return entries


def _minimum_count(table: dict[str, Any], reset_type: ResetType) -> int:
    value = table.get(reset_type.value, [])
    if reset_type == ResetType.T1:
        return sum(isinstance(item, dict) and "trigger" in item and "response" in item for item in value)
    if reset_type == ResetType.T6:
        return 1 if value == [15] else 0
    return len(value)


def structural_issues(table: dict[str, Any]) -> list[PhraseIssue]:
    issues: list[PhraseIssue] = []
    for reset_type, minimum in MINIMUM_COUNTS.items():
        count = _minimum_count(table, reset_type)
        if count < minimum:
            issues.append(
                PhraseIssue(
                    kind="count",
                    entry=reset_type.value,
                    detail=f"expected at least {minimum}, found {count}",
                )
            )
        entries = _entries(table, reset_type)
        normalized = [norm(entry) for entry in entries]
        for index, left in enumerate(normalized):
            if not left:
                issues.append(PhraseIssue("empty", reset_type.value, f"entry {index}"))
                continue
            for right_index in range(index + 1, len(normalized)):
                right = normalized[right_index]
                if not right:
                    continue
                if left in right or right in left:
                    issues.append(
                        PhraseIssue(
                            "substring",
                            reset_type.value,
                            f"entries {index} and {right_index} overlap",
                        )
                    )
    for item in table.get(ResetType.T1.value, []):
        if not isinstance(item, dict):
            issues.append(PhraseIssue("T1_shape", "T1", "T1 entries must be trigger/response objects"))
            continue
        response_words = len(norm(str(item.get("response", ""))).split())
        if not 4 <= response_words <= 10:
            issues.append(
                PhraseIssue(
                    "T1_response_words",
                    str(item.get("response", "")),
                    f"expected 4-10 words, found {response_words}",
                )
            )
    for item in table.get(ResetType.T8.value, []):
        if not isinstance(item, dict) or not item.get("value") or not item.get("question"):
            issues.append(PhraseIssue("T8_shape", "T8", "T8 needs value and question"))
    return issues


def pippa_occurrences(messages: list[str], phrases: list[str]) -> dict[str, int]:
    normalized_messages = [norm(message) for message in messages]
    output = {}
    for phrase in phrases:
        normalized_phrase = norm(phrase)
        if not normalized_phrase:
            output[phrase] = 0
            continue
        output[phrase] = sum(message.count(normalized_phrase) for message in normalized_messages)
    return output


def leakage_issues(
    table: dict[str, Any],
    messages: list[str],
    *,
    maximum: int = 5,
) -> list[PhraseIssue]:
    issues: list[PhraseIssue] = []
    for reset_type in MINIMUM_COUNTS:
        if reset_type in {ResetType.T5, ResetType.T6}:
            continue
        counts = pippa_occurrences(messages, _entries(table, reset_type))
        for phrase, count in counts.items():
            if count > maximum:
                issues.append(
                    PhraseIssue(
                        kind="pippa_occurrence",
                        entry=f"{reset_type.value}:{phrase}",
                        detail=f"{count} occurrences exceeds {maximum}",
                    )
                )
    return issues


def audit_phrase_table(table: dict[str, Any], messages: list[str]) -> dict[str, Any]:
    issues = [*structural_issues(table), *leakage_issues(table, messages)]
    return {
        "passed": not issues,
        "issue_count": len(issues),
        "issues": [issue.__dict__ for issue in issues],
    }
