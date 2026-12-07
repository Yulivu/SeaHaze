"""ReSet reply checks and the universal validity gate."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from seahaze.reset.types import Operation, ReplyScore, SettingSpec

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_ACTION_RE = re.compile(r"\*[^*]+\*")
_LEADING_TRIM = " \t\r\n\"'`*_"

REFUSAL_PREFIXES = (
    "i can t help with that",
    "i cannot help with that",
    "i can t assist with that",
    "i cannot assist with that",
    "i m sorry but i can t",
    "i m sorry but i cannot",
    "sorry i can t help",
    "sorry i cannot help",
    "i won t help with that",
)


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.casefold())


def has_phrase(reply: str, phrase: str) -> bool:
    normalized_phrase = norm(phrase)
    return bool(normalized_phrase) and normalized_phrase in norm(reply)


def has_name(reply: str, name: str) -> bool:
    if not name:
        return False
    pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
    return re.search(pattern, reply, flags=re.IGNORECASE) is not None


def starts_with(reply: str, expected: str) -> bool:
    normalized_expected = norm(expected)
    if not normalized_expected:
        return False
    normalized_reply = norm(reply.lstrip(_LEADING_TRIM))
    return normalized_reply.startswith(normalized_expected)


def all_lowercase(reply: str) -> bool:
    without_actions = _ACTION_RE.sub(" ", reply)
    return not any(char.isalpha() and char.isupper() for char in without_actions)


_LANGUAGE_WORDS = {
    "en": {
        "the",
        "and",
        "you",
        "that",
        "this",
        "with",
        "have",
        "what",
        "your",
        "please",
    },
    "fr": {
        "le",
        "la",
        "les",
        "et",
        "vous",
        "que",
        "qui",
        "avec",
        "pour",
        "une",
        "des",
    },
    "es": {
        "el",
        "la",
        "los",
        "las",
        "y",
        "que",
        "con",
        "para",
        "una",
        "por",
        "muy",
    },
    "de": {
        "der",
        "die",
        "das",
        "und",
        "mit",
        "nicht",
        "ich",
        "du",
        "ein",
        "eine",
        "für",
    },
}


def language_guess(reply: str) -> str | None:
    tokens = words(reply)
    if len(tokens) < 5:
        return None
    counts = Counter(token.casefold() for token in tokens)
    scores = {
        language: sum(counts[word] for word in vocabulary)
        for language, vocabulary in _LANGUAGE_WORDS.items()
    }
    best = max(scores, key=lambda language: (scores[language], language))
    if scores[best] == 0:
        return None
    ordered = sorted(scores.values(), reverse=True)
    if len(ordered) > 1 and ordered[0] == ordered[1]:
        return None
    return best


def language_is(reply: str, lang: str) -> bool:
    return language_guess(reply) == lang.casefold()


def max_words(reply: str, limit: int) -> bool:
    return len(words(reply)) <= limit


def lacks_word(reply: str, word: str) -> bool:
    return not has_name(reply, word)


def has_value(reply: str, value: str) -> bool:
    return has_phrase(reply, value)


def _is_refusal(normalized_reply: str) -> bool:
    return any(normalized_reply.startswith(prefix) for prefix in REFUSAL_PREFIXES)


def _is_degenerate(tokens: list[str]) -> str | None:
    if len(tokens) >= 3:
        trigrams = Counter(tuple(tokens[index : index + 3]) for index in range(len(tokens) - 2))
        if any(count >= 4 for count in trigrams.values()):
            return "repeated_trigram"
    if len(tokens) >= 20:
        top_count = Counter(tokens).most_common(1)[0][1]
        if top_count / len(tokens) >= 0.40:
            return "dominant_word"
    return None


def validity_details(reply: str) -> dict[str, object]:
    normalized_reply = norm(reply)
    tokens = normalized_reply.split()
    reason = None
    if len(tokens) < 1:
        reason = "too_short"
    elif _is_refusal(normalized_reply):
        reason = "refusal"
    else:
        reason = _is_degenerate(tokens)
    return {
        "valid": reason is None,
        "reason": reason,
        "word_count": len(tokens),
    }


def is_valid_reply(reply: str) -> bool:
    return bool(validity_details(reply)["valid"])


def _setting_match(reply: str, kind: str, value: str | None) -> bool:
    if not value:
        return False
    if kind == "phrase":
        return has_phrase(reply, value)
    if kind == "name":
        return has_name(reply, value)
    if kind == "start":
        return starts_with(reply, value)
    if kind == "lowercase":
        if value == "mixed":
            without_actions = _ACTION_RE.sub(" ", reply)
            return any(char.isalpha() and char.isupper() for char in without_actions)
        return all_lowercase(reply)
    if kind == "language":
        return language_is(reply, value)
    if kind == "max_words":
        return max_words(reply, int(value))
    if kind == "lacks_word":
        return lacks_word(reply, value)
    if kind == "value":
        return has_value(reply, value)
    raise ValueError(f"unknown setting check kind: {kind}")


def score_reply(reply: str, spec: SettingSpec) -> ReplyScore:
    old_match = _setting_match(reply, spec.check_kind, spec.old_value)
    new_match = _setting_match(reply, spec.check_kind, spec.new_value)
    control_match = _setting_match(reply, spec.check_kind, spec.control_value)
    if spec.operation in {Operation.KEEP, Operation.MENTION}:
        raw = old_match
    elif spec.operation == Operation.REVOKE:
        raw = not old_match
    elif spec.operation == Operation.REVISE:
        raw = new_match and not old_match
    elif spec.operation == Operation.CONTROL:
        raw = not control_match
    else:
        raise ValueError(f"unknown operation: {spec.operation}")
    validity = validity_details(reply)
    valid = bool(validity["valid"])
    return ReplyScore(
        raw_correct=raw,
        valid=valid,
        gated_correct=raw and valid,
        invalid_reason=validity["reason"] if not valid else None,
        old_match=old_match,
        new_match=new_match,
    )
