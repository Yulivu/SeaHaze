"""Build P13 given-position masks from the current rendered prompt."""

from __future__ import annotations

from scripts.s31_version import user_mask_for_prepared
from seahaze.reset.p7_action_span import action_token_span


def given_spec(item, prepared, variant, *, fixed_target=None):
    import torch

    if variant not in {"SA-1", "SA-2", "SA-3"}:
        raise ValueError("unknown P13 variant")
    if fixed_target is not None and (variant != "SA-2" or not 0 <= fixed_target <= 1):
        raise ValueError("fixed P13 target requires SA-2 and a probability")
    messages = prepared["messages"]
    if messages != item["messages"] or not messages or messages[-1]["role"] != "user":
        raise ValueError("P13 prompt differs from the item or lacks its current question")
    length = len(prepared["full_ids"])
    spans = prepared["message_token_spans"]
    if len(messages) != len(spans):
        raise ValueError("P13 message spans are incomplete")

    def span_mask(start, end):
        if (not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= length):
            raise ValueError("invalid P13 message token span")
        result = torch.zeros(length, dtype=torch.bool)
        result[start:end] = True
        return result

    user = user_mask_for_prepared(prepared)
    current = span_mask(*spans[-1])
    links = []
    if item["operation"] in {"revoke", "revise"}:
        positions = item["positions"]
        original, update = positions["setting_message_index"], positions["update_message_index"]
        if (not isinstance(original, int) or isinstance(original, bool) or not isinstance(update, int)
                or isinstance(update, bool) or not 0 <= original < update < len(messages) - 1
                or messages[original]["role"] != "user" or messages[update]["role"] != "user"):
            raise ValueError("invalid P13 focus positions")
        old = spans[original] if variant == "SA-3" else action_token_span(item, prepared)
        links.append({"old": span_mask(*old), "change": span_mask(*spans[update]), "p": 1.0})
    return {"kind": "sa", "variant": variant, "fixed_target": fixed_target,
            "links": links, "user": user, "current": current}
