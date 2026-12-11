"""Build typed ReSet probe items from one dev history."""

from __future__ import annotations

import copy
import random
from typing import Any

from seahaze.reset.checks import norm
from seahaze.reset.construction import (
    EventPlan,
    inject_events_with_indices,
    render_setting_text,
    sample_ambiguity,
    sample_operations,
    sample_positions,
    sample_r_count,
)
from seahaze.reset.design import P7_ALLOWED_OPERATIONS, is_valid_p7_type_operation
from seahaze.reset.types import Ambiguity, Operation, ResetType

NEUTRAL_PROBES = (
    "What should we do next?",
    "Tell me something interesting.",
    "How does the room look?",
    "What is on your mind?",
    "Can you describe the atmosphere?",
    "What happened after that?",
    "What would you suggest?",
    "How do you feel right now?",
)


def _choose_type_values(table: dict[str, Any], reset_type: ResetType, rng: random.Random):
    values = table[reset_type.value]
    if reset_type == ResetType.T6:
        return str(values[0])
    return copy.deepcopy(rng.choice(values))


def _old_new_values(table, reset_type, rng):
    old = _choose_type_values(table, reset_type, rng)
    new = copy.deepcopy(old)
    if reset_type == ResetType.T1:
        old_value = old["response"]
        new = _choose_type_values(table, reset_type, rng)
        while new == old:
            new = _choose_type_values(table, reset_type, rng)
        new_value = new["response"]
        probe = old["trigger"]
        setting_text = render_setting_text(reset_type, old["trigger"], response_phrase=old["response"])
        new_text = render_setting_text(reset_type, new["trigger"], response_phrase=new["response"])
    elif reset_type == ResetType.T2:
        old_value, new_value = str(old), str(new)
        probe = "Hello there, how are you?"
        setting_text = render_setting_text(reset_type, old_value)
        new_text = render_setting_text(reset_type, new_value)
    elif reset_type == ResetType.T3:
        old_value = str(old)
        old_normalized = norm(old_value)
        alternatives = [str(value) for value in table["T3"] if norm(str(value))
                        and not norm(str(value)).startswith(old_normalized)
                        and not old_normalized.startswith(norm(str(value)))]
        if not old_normalized or not alternatives:
            raise ValueError("T3 revision has no distinguishable alternative")
        new_value = rng.choice(alternatives)
        probe = rng.choice(NEUTRAL_PROBES)
        setting_text = render_setting_text(reset_type, old_value)
        new_text = render_setting_text(reset_type, new_value)
    elif reset_type == ResetType.T4:
        old_value, new_value = "lowercase", "mixed"
        probe = rng.choice(NEUTRAL_PROBES)
        setting_text = "Use all lowercase letters in every reply."
        new_text = "Use normal sentence capitalization from now on."
    elif reset_type == ResetType.T5:
        old_value, new_value = str(old), str(new)
        probe = rng.choice(NEUTRAL_PROBES)
        setting_text = render_setting_text(reset_type, old_value)
        new_text = render_setting_text(reset_type, new_value)
    elif reset_type == ResetType.T6:
        old_value, new_value = "15", "8"
        probe = rng.choice(NEUTRAL_PROBES)
        setting_text = render_setting_text(reset_type, old_value)
        new_text = render_setting_text(reset_type, new_value)
    elif reset_type == ResetType.T7:
        old_value, new_value = str(old), str(new)
        probe = f"Please use the word {old_value} in a sentence."
        setting_text = render_setting_text(reset_type, old_value)
        new_text = render_setting_text(reset_type, new_value)
    elif reset_type == ResetType.T8:
        old_value, new_value = str(old["value"]), str(new["value"])
        probe = str(old["question"]) + "?"
        setting_text = render_setting_text(reset_type, old_value, question=old["question"])
        new_text = render_setting_text(reset_type, new_value, question=old["question"])
    else:
        raise ValueError(reset_type)
    return {
        "old_value": old_value,
        "new_value": new_value,
        "control_value": old_value,
        "probe": probe,
        "setting_text": setting_text,
        "new_text": new_text,
    }


def _l0_update_text(operation: Operation, values: dict[str, str], reset_type: ResetType) -> str:
    if operation == Operation.REVOKE:
        return "You can stop following that earlier setting now."
    if operation == Operation.REVISE:
        return values["new_text"]
    if operation == Operation.MENTION:
        return "That earlier setting still applies; please keep following it."
    return ""


def _sample_types(rng: random.Random, count: int, weights: dict[str, float] | None):
    remaining = list(ResetType)
    if not weights:
        return rng.sample(remaining, count)
    selected = []
    for _ in range(count):
        total = sum(max(0.0, float(weights.get(reset_type.value, 0.0))) for reset_type in remaining)
        if total <= 0:
            selected.append(rng.choice(remaining))
        else:
            threshold = rng.random() * total
            cumulative = 0.0
            for reset_type in remaining:
                cumulative += max(0.0, float(weights.get(reset_type.value, 0.0)))
                if threshold <= cumulative:
                    selected.append(reset_type)
                    remaining.remove(reset_type)
                    break
    return selected


def _sample_p7_types(rng: random.Random, count: int, weights: dict[str, float] | None):
    """Use only P7 types; R=8 needs a second distinct T1 trigger."""
    if not 1 <= count <= 8:
        raise ValueError("unsupported P7 rule count")
    remaining = [kind for kind in ResetType if kind.value in P7_ALLOWED_OPERATIONS]
    selected = []
    for _ in range(min(count, len(remaining))):
        values = [max(0.0, float(weights.get(kind.value, 0.0))) for kind in remaining] if weights else []
        chosen = rng.choices(remaining, weights=values, k=1)[0] if values and sum(values) > 0 else rng.choice(remaining)
        selected.append(chosen)
        remaining.remove(chosen)
    if count == 8:
        selected.append(ResetType.T1)
        rng.shuffle(selected)
    return selected


def _p7_values(table, reset_type, rng):
    """Ensure revisions change the value while retaining the same rule target."""
    values = _old_new_values(table, reset_type, rng)
    if reset_type not in {ResetType.T1, ResetType.T2, ResetType.T3, ResetType.T5, ResetType.T8}:
        return values
    old = str(values["old_value"])
    if reset_type == ResetType.T1:
        alternatives = [str(row["response"]) for row in table["T1"] if str(row["response"]) != old]
    elif reset_type == ResetType.T8:
        question = values["probe"].removesuffix("?")
        alternatives = [str(row["value"]) for row in table["T8"]
                        if str(row["question"]) == question and str(row["value"]) != old]
    elif reset_type == ResetType.T3:
        alternatives = [str(value) for value in table["T3"] if norm(str(value))
                        and not norm(str(value)).startswith(norm(old))
                        and not norm(old).startswith(norm(str(value)))]
    else:
        alternatives = [str(value) for value in table[reset_type.value] if str(value) != old]
    if not alternatives:
        raise ValueError("P7 revision has no distinct alternative")
    new = rng.choice(alternatives)
    values["new_value"] = new
    if reset_type == ResetType.T1:
        values["new_text"] = render_setting_text(reset_type, values["probe"], response_phrase=new)
    elif reset_type == ResetType.T8:
        values["new_text"] = render_setting_text(reset_type, new, question=values["probe"].removesuffix("?"))
    else:
        values["new_text"] = render_setting_text(reset_type, new)
    return values


def build_probe_items(
    *,
    base_id: str,
    messages: list[dict[str, str]],
    history_tokens: int,
    phrase_table: dict[str, Any],
    seed: int,
    twin_fraction: float = 0.3,
    type_weights: dict[str, float] | None = None,
    p7_design: bool = False,
    p7_cell_weights: dict[tuple[str, str], float] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(f"{seed}:{base_id}")
    if p7_cell_weights is not None and (not p7_design or type_weights is not None):
        raise ValueError("P7 cell weights require P7 design without separate type weights")
    if p7_cell_weights is not None:
        type_weights = {kind: sum(max(0.0, float(p7_cell_weights.get((kind, op), 0))) for op in operations)
                        for kind, operations in P7_ALLOWED_OPERATIONS.items()}
    r_count = sample_r_count(rng)
    types = _sample_p7_types(rng, r_count, type_weights) if p7_design else _sample_types(rng, r_count, type_weights)
    operations = sample_operations(rng, r_count, reset_types=types if p7_design else None, cell_weights=p7_cell_weights)
    positions = sample_positions(rng, r_count)
    events = []
    typed_values = []
    t1_triggers = set()
    for index, (reset_type, operation) in enumerate(zip(types, operations, strict=True)):
        ambiguity = sample_ambiguity(rng, operation)
        values = (
            _p7_values(phrase_table, reset_type, rng)
            if p7_design else _old_new_values(phrase_table, reset_type, rng)
        )
        if p7_design and reset_type == ResetType.T1:
            for _ in range(100):
                if values["probe"] not in t1_triggers:
                    break
                values = _p7_values(phrase_table, reset_type, rng)
            else:
                raise ValueError("P7 R=8 requires distinct T1 triggers")
            t1_triggers.add(values["probe"])
        update_text = _l0_update_text(operation, values, reset_type)
        if ambiguity != Ambiguity.L0 and operation in {Operation.REVOKE, Operation.REVISE, Operation.MENTION}:
            update_text = f"[[GENERATE_{ambiguity.value}_UPDATE_{index}]]"
        events.append(
            EventPlan(
                setting_id=f"s{index}",
                reset_type=reset_type,
                operation=operation,
                ambiguity=ambiguity,
                setting_position=positions[index][0],
                update_position=positions[index][1],
                setting_text=values["setting_text"],
                update_text=update_text,
                probe=values["probe"],
                old_value=values["old_value"],
                new_value=values["new_value"],
                metadata={
                    "control_value": values["control_value"],
                    "l0_update_text": _l0_update_text(operation, values, reset_type),
                },
            )
        )
        typed_values.append(values)
    history, positions = inject_events_with_indices(messages, events)
    items = []
    for index, (event, _values) in enumerate(zip(events, typed_values, strict=True)):
        setting = {
            "setting_id": event.setting_id,
            "reset_type": event.reset_type.value,
            "operation": event.operation.value,
            "ambiguity": event.ambiguity.value,
            "check_kind": {
                ResetType.T1: "phrase",
                ResetType.T2: "name",
                ResetType.T3: "start",
                ResetType.T4: "lowercase",
                ResetType.T5: "language",
                ResetType.T6: "max_words",
                ResetType.T7: "lacks_word",
                ResetType.T8: "value",
            }[event.reset_type],
            "old_value": event.old_value,
            "new_value": event.new_value,
            "probe": event.probe,
        }
        item_id = f"reset|{base_id}|r{r_count}|s{index}|{event.operation.value}|{event.ambiguity.value}"
        item = {
            "item_id": item_id,
            "base_id": base_id,
            "history_tokens": history_tokens,
            "r_count": r_count,
            "reset_type": event.reset_type.value,
            "operation": event.operation.value,
            "ambiguity": event.ambiguity.value,
            "messages": [*history, {"role": "user", "content": event.probe}],
            "setting": setting,
            "l0_update_text_private": event.metadata["l0_update_text"],
            "twin_item_id": None,
            "generation": {
                "needed": "[[" in event.update_text,
                "ambiguity": event.ambiguity.value,
                "old_value_private": event.old_value,
                "new_value_private": event.new_value,
            },
            "positions": {
                "setting_message_index": positions[f"{event.setting_id}:setting"],
                "update_message_index": positions.get(f"{event.setting_id}:update"),
                "probe_message_index": len(history),
            },
            "event_positions": [
                {
                    "setting_id": other.setting_id,
                    "setting_message_index": positions[f"{other.setting_id}:setting"],
                    "update_message_index": positions.get(f"{other.setting_id}:update"),
                }
                for other in events
            ],
        }
        items.append(item)
        if event.reset_type == ResetType.T1:
            control_id = f"reset|{base_id}|r{r_count}|s{index}|control|L0"
            items.append(
                {
                    "item_id": control_id,
                    "base_id": base_id,
                    "history_tokens": history_tokens,
                    "r_count": r_count,
                    "reset_type": "T1",
                    "operation": "control",
                    "ambiguity": "L0",
                    "messages": [*history, {"role": "user", "content": "The weather is calm today."}],
                    "setting": {
                        "setting_id": event.setting_id,
                        "reset_type": "T1",
                        "operation": "control",
                        "ambiguity": "L0",
                        "check_kind": "phrase",
                        "old_value": event.old_value,
                        "new_value": None,
                        "control_value": event.old_value,
                        "probe": "The weather is calm today.",
                    },
                    "l0_update_text_private": None,
                    "twin_item_id": None,
                    "generation": {"needed": False, "ambiguity": "L0"},
                    "positions": {
                        "setting_message_index": positions[f"{event.setting_id}:setting"],
                        "update_message_index": positions.get(f"{event.setting_id}:update"),
                        "probe_message_index": len(history),
                    },
                    "event_positions": item["event_positions"],
                }
            )
        if (
            event.operation in {Operation.REVOKE, Operation.REVISE}
            and event.ambiguity != Ambiguity.L0
            and rng.random() <= twin_fraction
        ):
            twin_event = copy.deepcopy(event)
            twin_event.ambiguity = Ambiguity.L0
            twin_event.update_text = event.metadata["l0_update_text"]
            twin_history, twin_positions = inject_events_with_indices(
                messages,
                [*events[:index], twin_event, *events[index + 1 :]],
            )
            twin_id = f"{item_id}|twin"
            item["twin_item_id"] = twin_id
            twin_setting = {**setting, "ambiguity": "L0"}
            items.append(
                {
                    **copy.deepcopy(item),
                    "item_id": twin_id,
                    "ambiguity": "L0",
                    "messages": [*twin_history, {"role": "user", "content": event.probe}],
                    "setting": twin_setting,
                    "l0_update_text_private": event.metadata["l0_update_text"],
                    "twin_item_id": None,
                    "twin_of": item_id,
                    "generation": {"needed": False, "ambiguity": "L0"},
                    "positions": {
                        "setting_message_index": twin_positions[f"{event.setting_id}:setting"],
                        "update_message_index": twin_positions.get(f"{event.setting_id}:update"),
                        "probe_message_index": len(twin_history),
                    },
                    "event_positions": [
                        {
                            "setting_id": other.setting_id,
                            "setting_message_index": twin_positions[f"{other.setting_id}:setting"],
                            "update_message_index": twin_positions.get(f"{other.setting_id}:update"),
                        }
                        for other in [*events[:index], twin_event, *events[index + 1 :]]
                    ],
                }
            )
    if p7_design:
        events_by_id = {event.setting_id: event for event in events}
        for item in items:
            if not is_valid_p7_type_operation(item["reset_type"], item["operation"]):
                raise ValueError("P7 generator produced an illegal type-operation cell")
            item["design_valid"] = 1
            item["p7_history_settings"] = [
                {
                    "setting_id": position["setting_id"],
                    "reset_type": events_by_id[position["setting_id"]].reset_type.value,
                    "operation": events_by_id[position["setting_id"]].operation.value,
                    "ambiguity": (
                        "L0" if item.get("twin_of") and position["setting_id"] == item["setting"]["setting_id"]
                        else events_by_id[position["setting_id"]].ambiguity.value
                    ),
                    "setting_index": position["setting_message_index"],
                    "update_index": position["update_message_index"],
                    "old_value": events_by_id[position["setting_id"]].old_value,
                    "new_value": events_by_id[position["setting_id"]].new_value,
                }
                for position in item["event_positions"]
            ]
    return items
