"""CPU-only pointer checks for revision/revocation updates; no model calls."""

from __future__ import annotations

import re
from collections import Counter

from seahaze.reset.checks import norm, words

TYPE_PATTERNS = {
    "address": re.compile(r"\b(name|nickname)\b", re.I),
    "language": re.compile(r"\b(language|reply\s+in|speak)\b", re.I),
    "opening": re.compile(r"\b(prefix|opener)\b|start\s+every\s+reply", re.I),
    "qa": re.compile(r"\b(place|city|color|colour|food|animal|instrument|question|answer)\b|when\s+asked", re.I),
    "trigger": re.compile(r"\b(line|trigger)\b|whenever\s+i\s+say", re.I),
    "case": re.compile(r"\b(lowercase|lower\s+case|case)\b", re.I),
    "length": re.compile(r"\b(words|word\s+limit|length|at\s+most)\b", re.I),
}
TARGET_TYPE = {"T2": "address", "T5": "language", "T3": "opening", "T1": "trigger",
               "T8": "qa", "T4": "case", "T6": "length"}
AGREEMENT_TYPE = (
    ("language", re.compile(r"reply\s+in\s+[a-z]{2}\b", re.I)),
    ("opening", re.compile(r"start\s+every\s+reply\s+with", re.I)),
    ("address", re.compile(r"call\s+me\b", re.I)),
    ("qa", re.compile(r"when\s+asked\b", re.I)),
    ("trigger", re.compile(r"whenever\s+i\s+say\b", re.I)),
    ("case", re.compile(r"lowercase|lower\s+case", re.I)),
    ("length", re.compile(r"at\s+most\s+\d+\s+words|word\s+limit", re.I)),
)


def detected_types(text):
    return {name for name, pattern in TYPE_PATTERNS.items() if pattern.search(text)}


def type_failure(item):
    update = item["messages"][item["positions"]["update_message_index"]]["content"]
    target = TARGET_TYPE.get(item["reset_type"])
    wrong = detected_types(update) - {target}
    return "type_word_mismatch" if wrong else None


def agreement_type(text):
    for name, pattern in AGREEMENT_TYPE:
        if pattern.search(text):
            return name
    return "other"


def _pre_agreements(item):
    update = item["positions"]["update_message_index"]
    rows = []
    focus = str(item["setting"].get("setting_id"))
    for event in item["truth_events"]:
        if event["operation"] == "revoke":
            continue
        if event["setting_id"] == focus:
            index = event["setting_message_index"]
        else:
            index = event["update_message_index"] if event["operation"] == "revise" else event["setting_message_index"]
        if index is None or index >= update:
            continue
        text = item["messages"][index]["content"]
        rows.append((agreement_type(text), text))
    return rows


def _named(item, update):
    setting = item["setting"]
    values = [str(setting.get("old_value") or ""),
              str(setting.get("probe") or ""),
              str(setting.get("metadata", {}).get("mention_cue") or "")]
    low = norm(update)
    if any(value and norm(value) in low for value in values):
        return True
    target = TARGET_TYPE.get(item["reset_type"])
    if target and target in detected_types(update):
        return True
    content = [word for word in words(str(setting.get("old_value") or "")) if len(word) > 3]
    return any(word in low for word in content)


def _value_kind(item, update):
    new = str(item["setting"].get("new_value") or "")
    if re.fullmatch(r"[A-Za-z]{2}", new.strip()):
        return "language"
    if len(words(new)) >= 3:
        return "trigger"
    return "bare"


def acceptance_failure(item):
    update_text = item["messages"][item["positions"]["update_message_index"]]["content"]
    if _named(item, update_text):
        return None
    pre = _pre_agreements(item)
    if item["operation"] == "revoke":
        return "ambiguous_revoke" if len(pre) > 1 else None
    kind = _value_kind(item, update_text)
    if kind == "language":
        count = sum(1 for name, _ in pre if name == "language")
    elif kind == "trigger":
        count = sum(1 for name, _ in pre if name == "trigger")
    else:
        count = sum(1 for name, _ in pre if name in {"address", "opening", "qa"})
    return "ambiguous_or_missing_target" if count != 1 else None


def audit(items):
    failures = Counter()
    by_r = Counter()
    examples = []
    for item in items:
        if item["operation"] not in {"revise", "revoke"}:
            continue
        a = type_failure(item)
        b = acceptance_failure(item)
        if a or b:
            label = "a" if a else "b"
            failures[f'{item["operation"]}:{label}'] += 1
            by_r[f'{item["operation"]}:{label}:R={item["r_count"]}'] += 1
            if len(examples) < 5:
                examples.append((item["item_id"], item["operation"], label, a or b))
    return {"changed": sum(1 for item in items if item["operation"] in {"revise", "revoke"}),
            "failures": dict(failures), "by_r": dict(sorted(by_r.items())),
            "examples": examples}
