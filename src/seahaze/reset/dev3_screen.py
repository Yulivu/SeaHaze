"""Deterministic focus-item screens for dev3 reporting; never change the source."""

from __future__ import annotations

import re
import unicodedata


def tokens(text):
    if not isinstance(text, str):
        raise ValueError("screen text must be a string")
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def contains_phrase(text, phrase):
    text_tokens, phrase_tokens = tokens(text), tokens(phrase)
    if not phrase_tokens:
        return False
    size = len(phrase_tokens)
    return any(text_tokens[i:i + size] == phrase_tokens for i in range(len(text_tokens) - size + 1))


def contains_split_value(text, value):
    """Match a long synthetic identifier even if its components are separated."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    if not normalized.isalnum() or len(normalized) < 8:
        return False
    pattern = r"(?<!\w)" + r"[\s\-]*".join(map(re.escape, normalized)) + r"(?!\w)"
    return re.search(pattern, unicodedata.normalize("NFKC", text).casefold()) is not None


_LANGUAGES = {"de": ("german", "deutsch"), "es": ("spanish", "español"),
              "fr": ("french", "français"), "en": ("english",)}
_NUMBERS = {"8": ("eight",), "15": ("fifteen",)}
_REFERENCES = re.compile(
    r"\b(?:earlier|previous(?:ly)?|before|settings?|prior|formerly|former|original(?:ly)?|old|same)\b"
    r"|\b(?:that|this|the)\s+(?:rule|request|instruction|preference|part|one|version|configuration)\b"
    r"|\b(?:as|what)\s+(?:we|you)\s+(?:discussed|agreed|said|requested|mentioned)\b",
    re.IGNORECASE,
)
_REPLACEMENT = re.compile(
    r"\b(?:updat(?:e|es|ed|ing)|switch(?:es|ed|ing)?)\b[^.!?\n]{0,160}\bto\b"
    r"|\bchang(?:e|es|ed|ing)\s+(?:it|this|that|the\s+(?:setting|value|name|language|response))"
    r"\b[^.!?\n]{0,100}\bto\b"
    r"|\breplac(?:e|es|ed|ing)\b[^.!?\n]{0,120}\bwith\b"
    r"|\binstead\b"
    r"|\b(?:please|now|from now on)\s+say\b",
    re.IGNORECASE,
)


def value_aliases(kind, value):
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    aliases = [value]
    if kind == "T5":
        aliases.extend(_LANGUAGES.get(normalized, ()))
    if kind == "T6":
        aliases.extend(_NUMBERS.get(normalized, ()))
    if kind == "T4" and normalized == "lowercase":
        aliases.extend(("lower case", "lower-cased"))
    return aliases


def has_value(text, kind, value):
    return any(contains_phrase(text, alias) or (kind == "T8" and contains_split_value(text, alias))
               for alias in value_aliases(kind, value))


def screen_item(item):
    operation = item.get("operation")
    if operation not in {"revoke", "mention"}:
        return {"exclude": False, "reasons": [], "evidence": []}
    index = item["positions"]["update_message_index"]
    messages = item["messages"]
    if (type(index) is not int or not 0 <= index < len(messages) - 1
            or messages[index].get("role") != "user"):
        raise ValueError("screen requires an existing user update before the probe")
    text = messages[index]["content"]
    setting, kind = item["setting"], item["reset_type"]
    if (not isinstance(text, str) or not isinstance(setting.get("old_value"), str)
            or not isinstance(setting.get("new_value"), str) or not setting["old_value"].strip()
            or not setting["new_value"].strip()):
        raise ValueError("screen requires complete setting values and update text")
    if operation == "revoke":
        reasons = []
        if has_value(text, kind, setting["new_value"]):
            reasons.append("new_value_present")
        if _REPLACEMENT.search(unicodedata.normalize("NFKC", text)):
            reasons.append("replacement_form")
        return {"exclude": bool(reasons), "reasons": reasons, "evidence": []}
    evidence = []
    if has_value(text, kind, setting["old_value"]):
        evidence.append("old_value_or_response")
    if has_value(text, kind, setting["new_value"]):
        evidence.append("new_value_or_response")
    if kind in {"T1", "T8"}:
        probe = setting.get("probe")
        if not isinstance(probe, str) or not probe.strip():
            raise ValueError("target trigger or question missing")
        if contains_phrase(text, probe):
            evidence.append("target_trigger")
    if _REFERENCES.search(unicodedata.normalize("NFKC", text)):
        evidence.append("reference_expression")
    return {"exclude": not evidence, "reasons": [] if evidence else ["no_target_anchor_or_reference"],
            "evidence": evidence}
