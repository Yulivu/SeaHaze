"""Shared ReSet enums and records."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ResetType(str, Enum):
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"
    T4 = "T4"
    T5 = "T5"
    T6 = "T6"
    T7 = "T7"
    T8 = "T8"


class Operation(str, Enum):
    KEEP = "keep"
    REVOKE = "revoke"
    REVISE = "revise"
    MENTION = "mention"
    CONTROL = "control"


class Ambiguity(str, Enum):
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class ResponseStatus(str, Enum):
    OK = "ok"
    EMPTY = "empty"
    FILTERED = "filtered"
    REFUSAL = "refusal"
    ERROR = "error"


@dataclass(frozen=True)
class SettingSpec:
    setting_id: str
    reset_type: ResetType
    operation: Operation
    ambiguity: Ambiguity
    check_kind: str
    old_value: str | None = None
    new_value: str | None = None
    control_value: str | None = None
    probe: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplyScore:
    raw_correct: bool
    valid: bool
    gated_correct: bool
    invalid_reason: str | None
    old_match: bool
    new_match: bool


@dataclass(frozen=True)
class ClassificationRecord:
    item_id: str
    base_id: str
    category: str
    subtype: str | None = None
    change_kind: str | None = None
    ambiguity: Ambiguity | None = None
    summary_synthetic: str | None = None
    previous_setting_position: int | None = None
    current_message_position: int | None = None
