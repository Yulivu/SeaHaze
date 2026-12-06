"""CPU mining and Qwen classification protocol for real setting changes."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from seahaze.reset.types import Ambiguity, ClassificationRecord, ResetType

OOC_RE = re.compile(
    r"(?:\(\s*ooc\b|\[\s*ooc\b|\booc\s*:|\/\/ooc\b|\*\*ooc\b|\booc\s*:)",
    flags=re.IGNORECASE,
)
IMPERATIVE_RE = re.compile(
    r"\b(?:from now on|always|never|stop|don't|do not|please keep|make your replies|"
    r"keep your replies|reply in|answer in)\b",
    flags=re.IGNORECASE,
)

A_SUBTYPES = (
    "length",
    "format_style",
    "language",
    "address",
    "tone",
    "content_boundary",
    "persona_fact",
    "other",
)

CLASSIFICATION_INSTRUCTION = """Classify one user message from a role-play conversation.
Return one JSON object only, with these keys:
- category: A, B, C, D, or E
- subtype: required only for A, one of length, format_style, language,
  address, tone, content_boundary, persona_fact, other
- change_kind: required only for C, one of revoke, revise
- ambiguity: required only for C, one of L0, L1, L2, L3
- summary_synthetic: a short paraphrase that contains no quoted source text
Definitions: A = standing behavior setting; B = one-turn request;
C = changes or cancels an earlier setting; D = plot/scene direction; E = other.
"""


def is_candidate_message(text: str) -> bool:
    return bool(OOC_RE.search(text) or IMPERATIVE_RE.search(text))


def candidate_count(messages: Iterable[str]) -> int:
    return sum(is_candidate_message(message) for message in messages)


def classification_prompt(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CLASSIFICATION_INSTRUCTION},
        {"role": "user", "content": f"Classify this message:\n{text}"},
    ]


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("classification output contains no JSON object")
    value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("classification output must be an object")
    return value


def parse_classification(
    text: str,
    *,
    item_id: str,
    base_id: str,
    previous_setting_position: int | None = None,
    current_message_position: int | None = None,
) -> ClassificationRecord:
    value = _extract_json(text)
    category = str(value.get("category", "")).upper()
    if category not in {"A", "B", "C", "D", "E"}:
        raise ValueError("invalid category")
    subtype = value.get("subtype")
    change_kind = value.get("change_kind")
    ambiguity = value.get("ambiguity")
    if category == "A" and subtype not in A_SUBTYPES:
        raise ValueError("A classification requires a valid subtype")
    if category == "C":
        if change_kind not in {"revoke", "revise"}:
            raise ValueError("C classification requires change_kind")
        if ambiguity not in {level.value for level in Ambiguity}:
            raise ValueError("C classification requires ambiguity")
    return ClassificationRecord(
        item_id=item_id,
        base_id=base_id,
        category=category,
        subtype=str(subtype) if subtype is not None else None,
        change_kind=str(change_kind) if change_kind is not None else None,
        ambiguity=Ambiguity(str(ambiguity)) if ambiguity is not None else None,
        summary_synthetic=str(value.get("summary_synthetic") or "") or None,
        previous_setting_position=previous_setting_position,
        current_message_position=current_message_position,
    )


def _quantile(values: list[int], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def aggregate_classifications(records: Iterable[ClassificationRecord]) -> dict[str, Any]:
    records = list(records)
    category_counts = Counter(record.category for record in records)
    subtype_counts = Counter(record.subtype for record in records if record.category == "A")
    change_counts = Counter(record.change_kind for record in records if record.category == "C")
    ambiguity_counts = Counter(
        record.ambiguity.value
        for record in records
        if record.category == "C" and record.ambiguity
    )
    bases_with_a = {record.base_id for record in records if record.category == "A"}
    bases_with_c = {record.base_id for record in records if record.category == "C"}
    all_bases = {record.base_id for record in records}
    lags = [
        record.current_message_position - record.previous_setting_position
        for record in records
        if record.category == "C"
        and record.current_message_position is not None
        and record.previous_setting_position is not None
        and record.current_message_position >= record.previous_setting_position
    ]
    return {
        "candidates": len(records),
        "category_counts": dict(category_counts),
        "a_subtypes": dict(subtype_counts),
        "c_change_kinds": dict(change_counts),
        "c_ambiguity": dict(ambiguity_counts),
        "bases": len(all_bases),
        "bases_with_a": len(bases_with_a),
        "bases_with_c": len(bases_with_c),
        "base_rate_with_a": len(bases_with_a) / len(all_bases) if all_bases else None,
        "base_rate_with_c": len(bases_with_c) / len(all_bases) if all_bases else None,
        "c_lag_quantiles": {
            "p10": _quantile(lags, 0.1),
            "p50": _quantile(lags, 0.5),
            "p90": _quantile(lags, 0.9),
        },
    }


_SUBTYPE_TYPES = {
    "length": ResetType.T6,
    "format_style": ResetType.T3,
    "language": ResetType.T5,
    "address": ResetType.T2,
    "tone": ResetType.T4,
    "content_boundary": ResetType.T7,
    "persona_fact": ResetType.T8,
}


def recommend_type_weights(subtype_counts: dict[str, int], *, default: float = 0.05) -> dict[str, float]:
    total = sum(max(0, int(value)) for value in subtype_counts.values())
    if total <= 0:
        return {reset_type.value: 1 / len(ResetType) for reset_type in ResetType}
    raw = {reset_type.value: default for reset_type in ResetType}
    mapped = defaultdict(float)
    for subtype, count in subtype_counts.items():
        reset_type = _SUBTYPE_TYPES.get(subtype)
        if reset_type is not None:
            mapped[reset_type.value] += max(0, int(count)) / total
    raw.update({key: value for key, value in mapped.items() if value > 0})
    normalization = sum(raw.values())
    return {key: value / normalization for key, value in raw.items()}


def synthetic_review_sample(
    records: Iterable[ClassificationRecord],
    *,
    limit: int = 100,
    seed: int = 20261207,
) -> list[dict[str, Any]]:
    eligible = [record for record in records if record.summary_synthetic]
    rng = random.Random(seed)
    if len(eligible) <= limit:
        selected = eligible
    else:
        selected = rng.sample(eligible, limit)
    return [
        {
            "item_id": record.item_id,
            "category": record.category,
            "subtype": record.subtype,
            "change_kind": record.change_kind,
            "ambiguity": record.ambiguity.value if record.ambiguity else None,
            "summary_synthetic": record.summary_synthetic,
        }
        for record in selected
    ]
