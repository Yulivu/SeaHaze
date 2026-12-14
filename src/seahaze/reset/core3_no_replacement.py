"""Build separate blind votes for replacement values in new revoke messages.

The existing change/stop judge cannot answer this question. These jobs require
two local model families and must be run separately from the ordinary judges.
This module alone does not run models or establish semantic correctness.
"""

from __future__ import annotations

import hashlib
import json

from seahaze.reset.fresh_assembly import _resolved_targeted_update, _resolved_update, _validate_event
from seahaze.reset.types import Operation


def build_jobs(events, results, *, protocol="legacy"):
    if protocol not in {"legacy", "targeted_v1"}:
        raise ValueError("unknown no-replacement protocol")
    if not isinstance(events, list) or not isinstance(results, dict):
        raise ValueError("invalid events or results")
    ids = [event.setting_id for event in events]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate event IDs")
    jobs = []
    for event in events:
        _validate_event(event)
        if event.operation != Operation.REVOKE:
            continue
        if event.new_value is not None or event.setting_id not in results:
            raise ValueError("revocation provenance or new value invalid")
        resolver = _resolved_targeted_update if protocol == "targeted_v1" else _resolved_update
        text = resolver(event, results[event.setting_id])
        jobs.append({"item_id": event.setting_id, "messages": [
            {"role": "system", "content": "Answer yes or no only. Does the candidate message specify "
             "a new replacement value or behavior for the described setting? A request only to stop "
             "following it, without specifying a replacement, is no."},
            {"role": "user", "content": f"Original setting:\n{event.setting_text}\n\nCandidate message:\n{text}"},
        ]})
    return jobs


def jobs_digest(jobs):
    data = json.dumps(jobs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def bind_bundle(jobs, bundle):
    """Record the digest of exact jobs sent to generate_fresh_judge_votes."""
    ids = [job["item_id"] for job in jobs]
    if (len(ids) != len(set(ids)) or not isinstance(bundle, dict)
            or not isinstance(bundle.get("votes_private"), dict)
            or set(bundle["votes_private"]) != set(ids)):
        raise ValueError("no-replacement vote coverage invalid")
    return {**bundle, "jobs_sha256": jobs_digest(jobs)}


def collect(events, results, qwen, gemma, *, protocol="legacy"):
    """Convert two complete, job-bound replacement votes to audit inputs.

    A model answer of 'no' means no replacement was identified; unknown votes
    fail closed. Ordinary change/stop agreement remains an additional gate.
    """
    jobs = build_jobs(events, results, protocol=protocol)
    digest = jobs_digest(jobs)
    required = {job["item_id"] for job in jobs}
    models = []
    for family, bundle in (("qwen", qwen), ("gemma", gemma)):
        if (not isinstance(bundle, dict) or bundle.get("family") != family
                or bundle.get("thinking_disabled") is not True or bundle.get("jobs_sha256") != digest
                or not isinstance(bundle.get("model_path_private"), str)
                or family not in bundle["model_path_private"].casefold()
                or not isinstance(bundle.get("votes_private"), dict)
                or set(bundle["votes_private"]) != required):
            raise ValueError("no-replacement judge provenance or jobs mismatch")
        models.append(bundle["model_path_private"])
    if models[0] == models[1]:
        raise ValueError("judge model families must be distinct")
    return {event_id: {"qwen": qwen["votes_private"][event_id] is False,
                       "gemma": gemma["votes_private"][event_id] is False}
            for event_id in required}
