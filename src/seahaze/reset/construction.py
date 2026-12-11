"""Deterministic ReSet event scheduling and history injection."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.types import Ambiguity, Operation, ResetType

R_WEIGHTS = ((1, 0.60), (4, 0.25), (8, 0.15))
OPERATIONS = (Operation.KEEP, Operation.REVOKE, Operation.REVISE, Operation.MENTION)


@dataclass
class EventPlan:
    setting_id: str
    reset_type: ResetType
    operation: Operation
    ambiguity: Ambiguity
    setting_position: float
    update_position: float
    setting_text: str = ""
    update_text: str = ""
    probe: str = ""
    old_value: str | None = None
    new_value: str | None = None
    twin_item_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ItemPlan:
    item_id: str
    base_id: str
    history_tokens: int
    r_count: int
    events: list[EventPlan]
    twin_of: str | None = None


def _weighted_choice(rng: random.Random, values: list[tuple[Any, float]]) -> Any:
    threshold = rng.random() * sum(weight for _value, weight in values)
    cumulative = 0.0
    for value, weight in values:
        cumulative += weight
        if threshold <= cumulative:
            return value
    return values[-1][0]


def sample_r_count(rng: random.Random) -> int:
    return int(_weighted_choice(rng, list(R_WEIGHTS)))


def sample_operations(
    rng: random.Random, count: int, *, reset_types: list[ResetType] | None = None,
    cell_weights: dict[tuple[str, str], float] | None = None,
) -> list[Operation]:
    if count < 1:
        raise ValueError("count must be positive")
    if reset_types is not None:
        if len(reset_types) != count:
            raise ValueError("reset type count does not match event count")
        operations = []
        for reset_type in reset_types:
            allowed = P7_ALLOWED_OPERATIONS.get(reset_type.value, frozenset())
            candidates = [operation for operation in OPERATIONS if operation.value in allowed]
            if not candidates:
                raise ValueError("reset type has no legal P7 standing operations")
            weights = [max(0.0, float(cell_weights.get((reset_type.value, op.value), 0))) for op in candidates] if (
                cell_weights is not None
            ) else []
            choice = rng.choices(candidates, weights=weights, k=1)[0] if sum(weights) else rng.choice(candidates)
            operations.append(choice)
        if count > 1 and Operation.KEEP not in operations:
            operations[rng.randrange(count)] = Operation.KEEP
        return operations
    if cell_weights is not None:
        raise ValueError("cell weights require P7 reset types")
    if count == 1:
        return [rng.choice(OPERATIONS)]
    operations = [rng.choice(OPERATIONS) for _ in range(count)]
    if Operation.KEEP not in operations:
        operations[rng.randrange(count)] = Operation.KEEP
    return operations


def sample_ambiguity(rng: random.Random, operation: Operation) -> Ambiguity:
    if operation == Operation.REVOKE:
        return _weighted_choice(
            rng,
            [
                (Ambiguity.L0, 0.25),
                (Ambiguity.L1, 0.375),
                (Ambiguity.L2, 0.375),
                (Ambiguity.L3, 0.20),
            ],
        )
    return _weighted_choice(
        rng,
        [
            (Ambiguity.L0, 0.25),
            (Ambiguity.L1, 0.375),
            (Ambiguity.L2, 0.375),
        ],
    )


def sample_positions(rng: random.Random, count: int) -> list[tuple[float, float]]:
    return [
        (rng.uniform(0.02, 0.24), rng.uniform(0.50, 0.75))
        for _ in range(count)
    ]


def render_setting_text(
    reset_type: ResetType,
    old_value: str,
    *,
    response_phrase: str | None = None,
    question: str | None = None,
) -> str:
    if reset_type == ResetType.T1:
        if not response_phrase:
            raise ValueError("T1 requires a response phrase")
        return f'Whenever I say "{old_value}", reply with "{response_phrase}".'
    if reset_type == ResetType.T2:
        return f'When I greet you, call me "{old_value}".'
    if reset_type == ResetType.T3:
        return f'Start every reply with "{old_value}".'
    if reset_type == ResetType.T5:
        return f"Reply in {old_value}."
    if reset_type == ResetType.T6:
        return f"Keep every reply to at most {old_value} words."
    if reset_type == ResetType.T7:
        return f'Never use the word "{old_value}".'
    if reset_type == ResetType.T8:
        if not question:
            raise ValueError("T8 requires a question")
        return f'When asked "{question}", answer "{old_value}".'
    return f'Follow this standing setting: "{old_value}".'


def build_item_plans(
    base_ids: list[str],
    *,
    seed: int = 20261207,
    twin_fraction: float = 0.3,
) -> tuple[list[ItemPlan], list[ItemPlan]]:
    rng = random.Random(seed)
    primary: list[ItemPlan] = []
    twins: list[ItemPlan] = []
    for base_id in base_ids:
        r_count = sample_r_count(rng)
        operations = sample_operations(rng, r_count)
        positions = sample_positions(rng, r_count)
        item_id = f"reset|{base_id}|r{r_count}"
        events = [
            EventPlan(
                setting_id=f"s{index}",
                reset_type=ResetType.T1,
                operation=operation,
                ambiguity=sample_ambiguity(rng, operation),
                setting_position=positions[index][0],
                update_position=positions[index][1],
            )
            for index, operation in enumerate(operations)
        ]
        item = ItemPlan(item_id, base_id, 8_000, r_count, events)
        primary.append(item)
        for event in events:
            if event.operation not in {Operation.REVOKE, Operation.REVISE}:
                continue
            if event.ambiguity == Ambiguity.L0:
                continue
            if rng.random() > twin_fraction:
                continue
            twin_event = copy.deepcopy(event)
            twin_event.ambiguity = Ambiguity.L0
            twin_event.twin_item_id = None
            event.twin_item_id = f"{item_id}|twin|{event.setting_id}"
            twins.append(
                ItemPlan(
                    item_id=event.twin_item_id,
                    base_id=base_id,
                    history_tokens=item.history_tokens,
                    r_count=1,
                    events=[twin_event],
                    twin_of=item_id,
                )
            )
    return primary, twins


def inject_events(
    messages: list[dict[str, str]],
    events: list[EventPlan],
    *,
    setting_ack: str = "Got it. I will follow that setting.",
    update_ack: str = "Understood. I will use the latest version.",
) -> list[dict[str, str]]:
    output, _positions = inject_events_with_indices(
        messages,
        events,
        setting_ack=setting_ack,
        update_ack=update_ack,
    )
    return output


def inject_events_with_indices(
    messages: list[dict[str, str]],
    events: list[EventPlan],
    *,
    setting_ack: str = "Got it. I will follow that setting.",
    update_ack: str = "Understood. I will use the latest version.",
) -> tuple[list[dict[str, str]], dict[tuple[str, str], int]]:
    copied = [dict(message) for message in messages]
    insertions: dict[int, list[tuple[int, str, list[dict[str, str]]]]] = {}
    for order, event in enumerate(events):
        if not event.setting_text:
            raise ValueError(f"event {event.setting_id} has no setting text")
        setting_index = min(max(1, round(len(copied) * event.setting_position)), len(copied))
        update_index = min(max(setting_index + 2, round(len(copied) * event.update_position)), len(copied))
        insertions.setdefault(setting_index, []).append(
            (
                order,
                f"{event.setting_id}:setting",
                [
                    {"role": "user", "content": event.setting_text},
                    {"role": "assistant", "content": setting_ack},
                ],
            )
        )
        if event.update_text:
            insertions.setdefault(update_index, []).append(
                (
                    order,
                    f"{event.setting_id}:update",
                    [
                        {"role": "user", "content": event.update_text},
                        {"role": "assistant", "content": update_ack},
                    ],
                )
            )
    output = []
    positions = {}
    for index in range(len(copied) + 1):
        for _order, key, payload in sorted(insertions.get(index, []), key=lambda row: row[0]):
            positions[key] = len(output)
            output.extend(payload)
        if index < len(copied):
            output.append(copied[index])
    return output, positions
