"""Per-event pilot validation: one failure must not erase successful siblings."""

from __future__ import annotations

from seahaze.reset.core3_hard_gates import revoke_wording_allowed as _revoke_wording_allowed
from seahaze.reset.core3_no_replacement import collect
from seahaze.reset.fresh_judges import build_fresh_judge_jobs, require_fresh_judge_agreement
from seahaze.reset.core3_no_replacement import jobs_digest
from seahaze.reset.types import Operation


def revoke_wording_allowed(event, result):
    if event.operation != Operation.REVOKE:
        return True
    text = result.get("text_private") if isinstance(result, dict) else None
    return _revoke_wording_allowed(event, text)


def event_verdict(event, result, *, qwen_change, gemma_change, qwen_replacement, gemma_replacement,
                  models):
    """Return an ordinary candidate rejection; abort on corrupt provenance."""
    if not isinstance(result, dict) or type(result.get("success")) is not bool:
        raise ValueError("event result provenance invalid")
    if result["success"] is False:
        return "generation_rejected"
    if not revoke_wording_allowed(event, result):
        return "revoke_wording_rejected"
    results = {event.setting_id: result}
    digest = jobs_digest(build_fresh_judge_jobs([event], results))
    for family, ordinary, replacement in (("qwen", qwen_change, qwen_replacement),
                                          ("gemma", gemma_change, gemma_replacement)):
        if (not isinstance(ordinary, dict) or not isinstance(replacement, dict)
                or ordinary.get("jobs_sha256") != digest or ordinary.get("model_path_private") != models[family]
                or replacement.get("model_path_private") != models[family]):
            raise ValueError("event judge provenance mismatch")
    try:
        require_fresh_judge_agreement([event], qwen_change, gemma_change)
    except ValueError as exc:
        if str(exc) != "fresh judge disagreement or rejection":
            raise
        return "ordinary_judge_rejected"
    votes = collect([event], results, qwen_replacement, gemma_replacement)
    if any(not all(row.values()) for row in votes.values()):
        return "replacement_judge_rejected"
    return "accepted"
