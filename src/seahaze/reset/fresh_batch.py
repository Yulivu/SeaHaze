"""Batch the fresh pilot stages while retaining per-event failure isolation.

These functions do not load a model or write files. The caller is responsible
for private append-only checkpoints, resource guards and replacement IDs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from seahaze.reset.fresh_assembly import _CHANGED, assemble_fresh_history
from seahaze.reset.fresh_judges import build_fresh_judge_jobs, require_fresh_judge_agreement
from seahaze.reset.fresh_pilot import plan_pilot_events
from seahaze.reset.fresh_template import render_checked_fresh_prompt


def prepare_fresh_batch(assignments, *, phrase_table, index_limit=60, allow_source_reuse=False):
    """Plan events without constructing histories; source reuse must be explicit."""
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("fresh batch has no assignments")
    seen_indices, seen_sources, candidates, rejected = set(), set(), [], []
    for row in assignments:
        if not isinstance(row, dict):
            raise ValueError("invalid fresh batch assignment")
        index, source, seed = row.get("pilot_index"), row.get("source_id"), row.get("event_seed")
        if (type(index) is not int or index < 0 or (index_limit is not None and index >= index_limit)
                or index in seen_indices or not isinstance(source, str) or not source
                or (not allow_source_reuse and source in seen_sources)
                or type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError("duplicate or invalid fresh batch identity")
        seen_indices.add(index)
        seen_sources.add(source)
        try:
            events = plan_pilot_events(row, phrase_table)
        except ValueError as exc:
            if str(exc) not in {"fresh pilot T1 triggers collide", "P7 revision has no distinct alternative"}:
                raise
            rejected.append({"assignment": dict(row), "reason": "event_plan"})
            continue
        events = [replace(event, setting_id=f"pilot{index:02d}_{seed:016x}_s{i}")
                  for i, event in enumerate(events)]
        candidates.append({"assignment": dict(row), "events": events, "probe": events[0].probe})
    return candidates, rejected


def assemble_fresh_batch(candidates, *, sources, event_results, tokenizers):
    """Drop failed candidates; reconstruct and check each actual template."""
    if not isinstance(candidates, list) or not isinstance(sources, dict) or not isinstance(event_results, dict):
        raise ValueError("fresh batch inputs invalid")
    if not isinstance(tokenizers, dict) or set(tokenizers) != {"qwen", "gemma"}:
        raise ValueError("fresh batch requires both model templates")
    all_events = [event for candidate in candidates for event in candidate["events"]]
    all_ids = [event.setting_id for event in all_events]
    required = {event.setting_id for event in all_events if event.operation in _CHANGED}
    if len(all_ids) != len(set(all_ids)) or set(event_results) != required:
        raise ValueError("fresh batch event coverage invalid")
    ready, failures = [], Counter()
    for candidate in candidates:
        assignment, events = candidate["assignment"], candidate["events"]
        source = sources.get(assignment["source_id"])
        if source is None:
            failures["source"] += 1
            continue
        results = {event.setting_id: event_results[event.setting_id]
                   for event in events if event.operation in _CHANGED}
        if any(not isinstance(result, dict) or result.get("success") is not True for result in results.values()):
            failures["generation"] += 1
            continue
        args = {"source_messages": source, "events": events, "event_results": results,
                "probe": candidate["probe"]}
        try:
            assembled = assemble_fresh_history(**args)
            for tokenizer in tokenizers.values():
                render_checked_fresh_prompt(tokenizer=tokenizer, assembled=assembled, **args)
        except ValueError:
            failures["construction_or_template"] += 1
            continue
        ready.append({**candidate, "event_results": results, "assembled": assembled})
    return ready, dict(failures)


def fresh_batch_judge_jobs(ready):
    """Batch blind judge requests after all input templates have passed."""
    jobs = [job for candidate in ready
            for job in build_fresh_judge_jobs(candidate["events"], candidate["event_results"])]
    if len({job["item_id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate fresh batch judge job")
    return jobs


def accept_fresh_batch(ready, *, qwen, gemma):
    """Accept only complete unanimous per-item votes, without a third judge."""
    if not all(isinstance(bundle, dict) and isinstance(bundle.get("votes_private"), dict)
               for bundle in (qwen, gemma)):
        raise ValueError("fresh batch judge bundles missing")
    require_fresh_judge_agreement([], {**qwen, "votes_private": {}}, {**gemma, "votes_private": {}})
    event_ids = [event.setting_id for candidate in ready for event in candidate["events"]]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("fresh batch event identities are not unique")
    required = {event.setting_id for candidate in ready for event in candidate["events"]
                if event.operation in _CHANGED}
    if set(qwen["votes_private"]) != required or set(gemma["votes_private"]) != required:
        raise ValueError("fresh batch judge vote coverage invalid")
    accepted, rejected = [], 0
    for candidate in ready:
        events = candidate["events"]
        ids = {event.setting_id for event in events if event.operation in _CHANGED}
        left = {**qwen, "votes_private": {key: qwen["votes_private"][key] for key in ids}}
        right = {**gemma, "votes_private": {key: gemma["votes_private"][key] for key in ids}}
        try:
            votes = require_fresh_judge_agreement(events, left, right)
        except ValueError:
            rejected += 1
            continue
        assignment = candidate["assignment"]
        gate_events = [{"setting_id": event.setting_id, "reset_type": event.reset_type.value,
                        "operation": event.operation.value, **votes.get(event.setting_id, {})} for event in events]
        gate_row = {**assignment, "item_id": f"pilot{assignment['pilot_index']:02d}",
                    "source_verified": True, "generation_complete": True, "template_verified": True,
                    "events": gate_events}
        accepted.append({**candidate, "gate_row": gate_row})
    return accepted, rejected
