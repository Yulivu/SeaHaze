"""Produce one result per fresh event before any history is assembled.

No dialogue history is passed to the generator. Failed events are returned as
failures, never retried here; the caller must replace their source or seed.
Semantic acceptance by both judges is a separate gate.
"""

from __future__ import annotations

import json

from seahaze.reset.core3_hard_gates import contains_phrase
from seahaze.reset.fresh_assembly import _CHANGED, _clean_text, _resolved_update, _validate_event
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation
from seahaze.reset.updates import update_prompt


def generate_fresh_event_results(events, *, provider=None, seed, temperature=0, l0_variant=0,
                                 required_mention_cues=None):
    """Generate at most once per model-backed event, returning private results.

    If supplied, explicit mention cues are included in model prompts and
    independently validated in both model-backed and deterministic results.
    Omitting them preserves the earlier dev3 generation protocol.
    """
    if (not isinstance(events, list) or not events or type(seed) is not int
            or type(l0_variant) is not int or not 0 <= l0_variant <= 10):
        raise ValueError("fresh generation requires events and an integer seed")
    for event in events:
        _validate_event(event)
    ids = [event.setting_id for event in events]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate fresh event ID")
    if required_mention_cues is not None:
        if (not isinstance(required_mention_cues, dict)
                or set(required_mention_cues) != {event.setting_id for event in events
                                                   if event.operation == Operation.MENTION}):
            raise ValueError("required mention cue coverage invalid")
        for event in events:
            if event.operation != Operation.MENTION:
                continue
            cue = required_mention_cues[event.setting_id]
            if (not _clean_text(cue) or not contains_phrase(cue, cue)
                    or contains_phrase(cue, event.old_value)):
                raise ValueError("required mention cue invalid")

    def check_cue(event, text):
        if (required_mention_cues is not None and event.operation == Operation.MENTION
                and not contains_phrase(text, required_mention_cues[event.setting_id])):
            raise ValueError("generated mention lacks required cue")
    model_events = [event for event in events if event.operation in _CHANGED and event.ambiguity != Ambiguity.L0]
    if model_events:
        if not isinstance(provider, VLLMTextProvider):
            raise ValueError("fresh generation requires a local vLLM provider")
        config = getattr(provider, "config", None)
        if not config or (getattr(config, "chat_template_kwargs", None) or {}).get("enable_thinking") is not False:
            raise ValueError("fresh generation requires thinking disabled")
    results = {}
    for event in events:
        if event.operation not in _CHANGED or event.ambiguity != Ambiguity.L0:
            continue
        text = event.metadata.get("l0_update_text") if isinstance(event.metadata, dict) else None
        if l0_variant and isinstance(text, str):
            prefixes = ("To clarify: ", "Please note: ", "For clarity: ", "As a reminder: ",
                        "Let me be clear: ", "A quick clarification: ", "Please understand: ",
                        "For the record: ", "To be clear: ", "One clarification: ")
            text = prefixes[l0_variant - 1] + text
        candidate = {"success": True, "source": "deterministic_l0", "text_private": text}
        try:
            _resolved_update(event, candidate)
            check_cue(event, text)
        except ValueError:
            results[event.setting_id] = {"success": False, "source": "deterministic_l0", "text_private": None}
        else:
            results[event.setting_id] = candidate

    if model_events:
        jobs = []
        for event in model_events:
            setting = {"reset_type": event.reset_type.value, "operation": event.operation.value,
                       "ambiguity": event.ambiguity.value, "old_value": event.old_value,
                       "new_value": event.new_value}
            messages = update_prompt({"setting": setting})
            if required_mention_cues is not None and event.operation == Operation.MENTION:
                cue = required_mention_cues[event.setting_id]
                messages[-1]["content"] += f"\nInclude this exact phrase: {json.dumps(cue, ensure_ascii=False)}"
            jobs.append({"item_id": event.setting_id, "messages": messages})
        kwargs = {"max_new_tokens": 64, "seed": seed}
        if temperature:
            kwargs["temperature"] = temperature
        completions = provider.generate(jobs, **kwargs)
        if len(completions) != len(jobs):
            raise ValueError("fresh generation result coverage mismatch")
        for event, completion in zip(model_events, completions, strict=True):
            text = getattr(completion, "text", None)
            tokens = getattr(completion, "output_tokens", None)
            status = getattr(completion, "provider_status", None)
            candidate = {"success": True, "source": "model", "text_private": text.strip()
                         if isinstance(text, str) else None,
                         "thinking_disabled": True, "attempt_count": 1}
            try:
                if type(tokens) is not int or not 1 <= tokens <= 64 or status not in {"stop", "ok"}:
                    raise ValueError("incomplete model result")
                _resolved_update(event, candidate)
                check_cue(event, candidate["text_private"])
            except ValueError:
                results[event.setting_id] = {"success": False, "source": "model", "text_private": None,
                                             "thinking_disabled": True, "attempt_count": 1}
            else:
                results[event.setting_id] = candidate
    return results
