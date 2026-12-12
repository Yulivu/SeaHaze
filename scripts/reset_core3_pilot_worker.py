#!/usr/bin/env python3
"""Per-item model-job primitives for demo/core3 pilots.

This module is not a GPU queue. A future runner must supply guarded local model
providers, atomic item checkpoints, cutoff registration and dependency checks.
"""

from __future__ import annotations

import hashlib
import json

from scripts.reset_dev3_retry_worker import event_from_raw
from seahaze.reset.core3_no_replacement import bind_bundle, build_jobs
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.fresh_judges import build_fresh_judge_jobs, generate_fresh_judge_votes
from seahaze.reset.types import Operation


def plan_digest(record):
    raw = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def generate_and_judge(record, provider, *, seed, temperature=0, l0_variant=0):
    """Perform Qwen generation and both independent Qwen judgments for one item."""
    digest = plan_digest(record)
    if record.get("status") != "event_plan_only":
        return {"plan_sha256": digest, "status": "plan_rejected"}
    events = [event_from_raw(value) for value in record["events"]]
    cues = {event.setting_id: event.metadata.get("mention_cue") for event in events
            if event.operation == Operation.MENTION}
    results = generate_fresh_event_results(events, provider=provider, seed=seed, temperature=temperature,
                                           l0_variant=l0_variant, required_mention_cues=cues)
    if any(value.get("success") is not True for value in results.values()):
        return {"plan_sha256": digest, "status": "generation_rejected", "results": results}
    ordinary = build_fresh_judge_jobs(events, results)
    replacement = build_jobs(events, results)
    change_votes = bind_bundle(ordinary, generate_fresh_judge_votes(provider, ordinary, family="qwen", seed=seed))
    replacement_votes = bind_bundle(replacement, generate_fresh_judge_votes(provider, replacement,
                                                                             family="qwen", seed=seed))
    return {"plan_sha256": digest, "status": "qwen_complete", "results": results,
            "qwen_change": change_votes, "qwen_replacement": replacement_votes}


def gemma_judge(record, request, provider, *, seed):
    """Recreate, rather than trust, the two Gemma job sets for one item."""
    if request.get("plan_sha256") != plan_digest(record) or request.get("status") != "qwen_complete":
        raise ValueError("pilot request identity or status invalid")
    events = [event_from_raw(value) for value in record["events"]]
    results = request["results"]
    ordinary = build_fresh_judge_jobs(events, results)
    replacement = build_jobs(events, results)
    change_votes = bind_bundle(ordinary, generate_fresh_judge_votes(provider, ordinary, family="gemma", seed=seed))
    replacement_votes = bind_bundle(replacement, generate_fresh_judge_votes(provider, replacement,
                                                                             family="gemma", seed=seed))
    return {"plan_sha256": plan_digest(record), "status": "gemma_complete",
            "gemma_change": change_votes, "gemma_replacement": replacement_votes}
