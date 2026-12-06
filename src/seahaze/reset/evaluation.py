"""Attach ReSet checks to model response rows."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from seahaze.reset.checks import score_reply, validity_details
from seahaze.reset.types import Ambiguity, Operation, ResetType, ResponseStatus, SettingSpec


def setting_spec_from_dict(value: dict[str, Any]) -> SettingSpec:
    return SettingSpec(
        setting_id=str(value["setting_id"]),
        reset_type=ResetType(str(value["reset_type"])),
        operation=Operation(str(value["operation"])),
        ambiguity=Ambiguity(str(value["ambiguity"])),
        check_kind=str(value["check_kind"]),
        old_value=value.get("old_value"),
        new_value=value.get("new_value"),
        control_value=value.get("control_value"),
        probe=value.get("probe"),
        metadata=dict(value.get("metadata", {})),
    )


def scored_response(item: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    spec = setting_spec_from_dict(item["setting"])
    text = response.get("response_text_private") or ""
    details = validity_details(str(text))
    status = str(response.get("status", ResponseStatus.OK.value))
    if status != ResponseStatus.OK.value:
        score = score_reply("", spec)
        raw = False
        gated = False
        valid = False
        reason = status
    else:
        score = score_reply(str(text), spec)
        raw = score.raw_correct
        gated = score.gated_correct
        valid = score.valid
        reason = score.invalid_reason
    return {
        "item_id": item["item_id"],
        "base_id": item.get("base_id", item["item_id"]),
        "condition": response["condition"],
        "reset_type": spec.reset_type.value,
        "operation": spec.operation.value,
        "ambiguity": spec.ambiguity.value,
        "r_count": item.get("r_count"),
        "history_tokens": item.get("history_tokens"),
        "raw_correct": raw,
        "gated_correct": gated,
        "valid": valid,
        "invalid_reason": reason,
        "word_count": details["word_count"],
        "status": status,
        "input_tokens": response.get("input_tokens", 0),
        "output_tokens": response.get("output_tokens", 0),
    }


def score_responses(
    items: Iterable[dict[str, Any]],
    responses: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(item["item_id"]): item for item in items}
    output = []
    for response in responses:
        item = by_id.get(str(response["item_id"]))
        if item is None:
            continue
        output.append(scored_response(item, response))
    return output
