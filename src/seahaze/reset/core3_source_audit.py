"""Conservative checks on original core3 replies, not semantic certification."""

from __future__ import annotations

import re
from collections import Counter

from seahaze.reset.checks import has_name, language_guess
from seahaze.reset.core3_hard_gates import contains_phrase
from seahaze.reset.fresh_assembly import _check_source
from seahaze.reset.history_v2 import _is_active


def merge_source_turns(messages):
    """Merge only adjacent same-role turns; retain original index groups."""
    _check_source(messages)
    merged, groups = [], []
    for index, message in enumerate(messages):
        if merged and merged[-1]["role"] == message["role"]:
            merged[-1]["content"] += "\n" + message["content"]
            groups[-1].append(index)
        else:
            merged.append(dict(message))
            groups.append([index])
    _check_source(merged)
    return merged, groups


def audit_source_replies(assembled, events, settings):
    """Return detected conflicts and coverage; missing semantic checks stay unknown.

    Exact T1/T8 trigger matches and a narrow greeting pattern are sufficient
    triggers, not exhaustive detection. T5 uses the existing language heuristic;
    a disagreement is a *possible* conflict, not proof of language or violation.
    """
    messages = assembled["messages"]
    source_indices = set(assembled["source_message_indices"])
    conflicts, coverage = [], Counter()
    for index in sorted(source_indices):
        if messages[index]["role"] != "assistant":
            continue
        prior = messages[index - 1] if index - 1 in source_indices and index > 0 else None
        for event, setting in zip(events, settings, strict=True):
            active, changed = _is_active(setting, index, probe_index=assembled["probe_message_index"])
            if not active:
                continue
            kind = setting.reset_type
            text = messages[index]["content"]
            value = setting.new_value if changed else setting.old_value
            if kind in {"T3", "T4", "T6"}:
                coverage[f"{kind}:checked_by_replies_valid"] += 1
                continue
            if kind == "T5":
                guess = language_guess(text)
                target = {"english": "en", "french": "fr", "spanish": "es", "german": "de"}.get(
                    value.casefold(), value.casefold())
                if target not in {"en", "fr", "es", "de"} or guess is None:
                    coverage["T5:unknown"] += 1
                elif guess != target:
                    coverage["T5:heuristic_disagreement"] += 1
                    conflicts.append({"type": kind, "index": index, "reason": "language_heuristic_disagreement"})
                else:
                    coverage["T5:heuristic_agreement"] += 1
                continue
            if prior is None or prior["role"] != "user":
                coverage[f"{kind}:unknown_trigger"] += 1
                continue
            request = prior["content"]
            if kind == "T2":
                triggered = bool(re.match(r"\s*(?:hi|hello|hey|greetings)\b", request, re.I))
                match = has_name(text, value)
            elif kind in {"T1", "T8"}:
                # The control probe is deliberately unrelated to the T1 trigger.
                quoted = re.search(r'"([^"]+)"', event.setting_text)
                if not quoted:
                    coverage[f"{kind}:unknown_trigger"] += 1
                    continue
                triggered = contains_phrase(request, quoted.group(1))
                match = contains_phrase(text, value)
            else:
                coverage[f"{kind}:unknown"] += 1
                continue
            if not triggered:
                # A paraphrase or contextual greeting could still trigger it.
                coverage[f"{kind}:unknown_trigger"] += 1
            elif not match:
                coverage[f"{kind}:detected_conflict"] += 1
                conflicts.append({"type": kind, "index": index, "reason": "triggered_value_missing"})
            else:
                coverage[f"{kind}:matched"] += 1
    return {"conflicts": conflicts, "coverage": dict(coverage), "semantic_completeness": "unknown"}
