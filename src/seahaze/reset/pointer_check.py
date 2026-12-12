"""CPU-only pointer checks for revision updates; no model calls."""

from __future__ import annotations

from collections import Counter

from seahaze.reset.checks import norm

TYPE_WORDS = {
    "T2": ("name", "call me", "call", "address", "greet"),
    "T5": ("language", "reply in", "speak", "locale"),
    "T3": ("opener", "prefix", "start every reply", "begin every reply", "start"),
    "T1": ("line", "reply", "whenever i say", "trigger", "respond"),
    "T8": ("answer", "when asked", "question"),
    "T4": ("lowercase", "lower case", "case"),
    "T6": ("words", "word limit", "length", "at most"),
}


def _texts(item):
    messages = item["messages"]
    active = []
    for event in item["truth_events"]:
        if event["operation"] == "revoke":
            continue
        index = event["update_message_index"] if event["operation"] == "revise" else event["setting_message_index"]
        active.append((event, messages[index]["content"]))
    return active


def type_word_failure(item):
    update = item["messages"][item["positions"]["update_message_index"]]["content"]
    words = TYPE_WORDS.get(item["reset_type"])
    if not words:
        return "unknown_type"
    low = norm(update)
    if not any(word in low for word in words):
        return "type_word_mismatch"
    return None


def acceptance_failure(item):
    """If the update names no cue/value, exactly one active agreement may accept it."""
    setting = item["setting"]
    update = item["messages"][item["positions"]["update_message_index"]]["content"]
    new = norm(str(setting.get("new_value") or ""))
    old = norm(str(setting.get("old_value") or ""))
    probe = norm(str(setting.get("probe") or ""))
    cue = norm(str(setting.get("metadata", {}).get("mention_cue") or ""))
    low = norm(update)
    named = any(value and value in low for value in (new, old, probe, cue))
    if named:
        return None
    if not new:
        return "missing_new_value"
    accepting = []
    for event, text in _texts(item):
        body = norm(text)
        if new in body and event["operation"] != "revoke":
            accepting.append(event["setting_id"])
    target = str(item["setting"]["setting_id"])
    if len(accepting) != 1 or accepting[0] != target:
        return "ambiguous_or_missing_target"
    return None


def audit(items):
    failures = Counter()
    by_r = Counter()
    examples = []
    for item in items:
        if item["operation"] != "revise":
            continue
        a = type_word_failure(item)
        b = acceptance_failure(item)
        if a or b:
            label = "a" if a else "b"
            failures[label] += 1
            by_r[f'{label}:R={item["r_count"]}'] += 1
            if len(examples) < 5:
                examples.append((item["item_id"], label, a or b))
    return {"revise": sum(1 for item in items if item["operation"] == "revise"),
            "failures": dict(failures), "by_r": dict(sorted(by_r.items())),
            "examples": examples}
