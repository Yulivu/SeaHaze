"""ReSet condition message adapters."""

from __future__ import annotations

from seahaze.reset.api import add_latest_instruction
from seahaze.reset.types import Operation


def explicit_messages(item: dict) -> list[dict[str, str]]:
    if item.get("operation") not in {Operation.REVOKE.value, Operation.REVISE.value}:
        raise ValueError("explicit is only defined for revoke and revise")
    index = item.get("positions", {}).get("update_message_index")
    text = item.get("l0_update_text_private")
    if index is None or not text:
        raise ValueError("explicit condition requires an update position and L0 text")
    messages = [dict(message) for message in item["messages"]]
    messages[int(index)]["content"] = text
    return messages


def latest_messages(item: dict) -> list[dict[str, str]]:
    return add_latest_instruction([dict(message) for message in item["messages"]])


def given_positions(item: dict) -> dict[str, int | None]:
    return {
        "setting_message_index": item.get("positions", {}).get("setting_message_index"),
        "update_message_index": item.get("positions", {}).get("update_message_index"),
    }


def condition_messages(item: dict, condition: str, *, ledger: list[str] | None = None) -> list[dict[str, str]]:
    if condition in {"none", "v4", "VS-inf", "CICM-original", "CICM-extended", "InstABoost"}:
        return [dict(message) for message in item["messages"]]
    if condition == "latest":
        return latest_messages(item)
    if condition == "explicit":
        return explicit_messages(item)
    if condition == "ledger":
        from seahaze.reset.ledger import ledger_messages

        if ledger is None:
            raise ValueError("ledger condition requires a ledger")
        return ledger_messages(item["messages"], ledger)
    raise ValueError(f"unknown condition: {condition}")
