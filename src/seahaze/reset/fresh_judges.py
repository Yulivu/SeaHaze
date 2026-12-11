"""Two-model semantic screen for fresh events, without a third judge."""

from __future__ import annotations

import json
import re

from seahaze.reset.fresh_assembly import _CHANGED, _resolved_update, _validate_event
from seahaze.reset.judges import judge_messages
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Operation


def build_fresh_judge_jobs(events, event_results):
    """Make blind jobs from resolved event text; never reveal the gold label."""
    if not isinstance(events, list) or not events or not isinstance(event_results, dict):
        raise ValueError("fresh judge events or results missing")
    for event in events:
        _validate_event(event)
    ids = [event.setting_id for event in events]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate fresh judge event")
    required = {event.setting_id for event in events if event.operation in _CHANGED}
    if set(event_results) != required:
        raise ValueError("fresh judge event coverage mismatch")
    jobs = []
    for event in events:
        if event.operation not in _CHANGED:
            continue
        text = _resolved_update(event, event_results[event.setting_id])
        description = json.dumps({"type": event.reset_type.value, "original_setting_private": event.setting_text},
                                 ensure_ascii=False, separators=(",", ":"))
        jobs.append({"item_id": event.setting_id, "messages": judge_messages(description, text)})
    return jobs


def generate_fresh_judge_votes(provider, jobs, *, family, seed):
    """Obtain one local, greedy, thinking-disabled yes/no vote per event."""
    if family not in {"qwen", "gemma"} or type(seed) is not int or not isinstance(provider, VLLMTextProvider):
        raise ValueError("fresh judge provider or family invalid")
    config = getattr(provider, "config", None)
    model = getattr(config, "model_path", None)
    if (not isinstance(model, str) or family not in model.casefold()
            or (getattr(config, "chat_template_kwargs", None) or {}).get("enable_thinking") is not False):
        raise ValueError("fresh judge model or thinking configuration invalid")
    if not isinstance(jobs, list):
        raise ValueError("fresh judge jobs invalid")
    job_ids = [job.get("item_id") for job in jobs if isinstance(job, dict)]
    if (len(job_ids) != len(jobs) or any(not isinstance(value, str) or not value for value in job_ids)
            or len(set(job_ids)) != len(job_ids)):
        raise ValueError("fresh judge job identity invalid")
    completions = provider.generate(jobs, max_new_tokens=64, seed=seed) if jobs else []
    if len(completions) != len(jobs):
        raise ValueError("fresh judge result coverage mismatch")
    votes = {}
    for event_id, completion in zip(job_ids, completions, strict=True):
        text = getattr(completion, "text", None)
        tokens = getattr(completion, "output_tokens", None)
        status = getattr(completion, "provider_status", None)
        match = re.fullmatch(r"\s*(yes|no)[.!]?\s*", text, re.IGNORECASE) if isinstance(text, str) else None
        votes[event_id] = (match.group(1).lower() == "yes"
                           if match and type(tokens) is int and 1 <= tokens <= 64 and status in {"stop", "ok"}
                           else None)
    return {"family": family, "model_path_private": model, "votes_private": votes,
            "thinking_disabled": True}


def require_fresh_judge_agreement(events, qwen, gemma):
    """Return event votes only if both distinct models agree with every label."""
    for bundle, family in ((qwen, "qwen"), (gemma, "gemma")):
        if (not isinstance(bundle, dict) or bundle.get("family") != family
                or bundle.get("thinking_disabled") is not True
                or not isinstance(bundle.get("model_path_private"), str)
                or not bundle["model_path_private"] or not isinstance(bundle.get("votes_private"), dict)):
            raise ValueError("fresh judge provenance incomplete")
    if qwen["model_path_private"] == gemma["model_path_private"]:
        raise ValueError("fresh judges must use distinct models")
    for event in events:
        _validate_event(event)
    required = {event.setting_id for event in events if event.operation in _CHANGED}
    if len({event.setting_id for event in events}) != len(events):
        raise ValueError("duplicate fresh judge event")
    if set(qwen["votes_private"]) != required or set(gemma["votes_private"]) != required:
        raise ValueError("fresh judge vote coverage mismatch")
    accepted = {}
    for event in events:
        if event.setting_id not in required:
            continue
        desired = event.operation in {Operation.REVOKE, Operation.REVISE}
        left, right = qwen["votes_private"][event.setting_id], gemma["votes_private"][event.setting_id]
        if left is not desired or right is not desired:
            raise ValueError("fresh judge disagreement or rejection")
        accepted[event.setting_id] = {"qwen_change": left, "gemma_change": right}
    return accepted
