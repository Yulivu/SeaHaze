"""Connect independent semantic and source-preserving pilot checks.

This module runs no model, does not establish source identity, and does not
replace final split, template, design, quota, and base-rate checks. Callers must
load source messages using the verified split and persist all rejected inputs.
"""

from __future__ import annotations

from scripts.reset_core3_construction import construct
from seahaze.reset.core3_hard_gates import audit
from seahaze.reset.core3_no_replacement import collect, jobs_digest
from seahaze.reset.fresh_judges import build_fresh_judge_jobs, require_fresh_judge_agreement


def accept_candidate(*, source_messages, events, results, probe, acknowledgments, tokenizers,
                     qwen_change, gemma_change, qwen_replacement, gemma_replacement):
    """Reconstruct one candidate only after both families' bound judgments."""
    change_jobs = build_fresh_judge_jobs(events, results)
    digest = jobs_digest(change_jobs)
    for family, bundle in (("qwen", qwen_change), ("gemma", gemma_change)):
        if (not isinstance(bundle, dict) or bundle.get("jobs_sha256") != digest
                or not isinstance(bundle.get("model_path_private"), str)
                or family not in bundle["model_path_private"].casefold()):
            raise ValueError("change-judge job or model provenance mismatch")
    for ordinary, replacement in ((qwen_change, qwen_replacement), (gemma_change, gemma_replacement)):
        if (not isinstance(replacement, dict)
                or ordinary["model_path_private"] != replacement.get("model_path_private")):
            raise ValueError("judge model changed between checks")
    require_fresh_judge_agreement(events, qwen_change, gemma_change)
    no_replacement = collect(events, results, qwen_replacement, gemma_replacement)
    if any(not all(votes.values()) for votes in no_replacement.values()):
        raise ValueError("a revoke has a replacement or an unknown vote")
    candidate = construct(source_messages=source_messages, events=events, event_results=results, probe=probe,
                          acknowledgments=acknowledgments, tokenizers=tokenizers)
    return candidate, no_replacement


def aggregate(candidates, *, acknowledgments, no_replacement):
    """Run the aggregate five-check component; this is not final acceptance."""
    result = audit(candidates, acknowledgments, no_replacement)
    return {"stage": "five_hard_check_component", **result,
            "final_dataset_accepted": False,
            "remaining": ["source isolation and per-source history limit", "P7 quotas and base rates",
                          "final dataset identity, model-input rendering, and independent semantic review"]}
