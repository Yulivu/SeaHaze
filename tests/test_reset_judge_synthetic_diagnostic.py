import pytest

from scripts import reset_judge_synthetic_diagnostic as diagnostic


def test_diagnostic_is_synthetic_and_never_produces_candidate_votes():
    jobs = diagnostic.synthetic_jobs()
    scores = [{"item_id": job["item_id"], "score": 1.0 if job["expected"] else -1.0} for job in jobs]
    summary = diagnostic.summarize(jobs, scores)
    assert summary["diagnostic_only"] is True and summary["candidate_judgments"] == 0
    assert summary["threshold_minus_two_correct"] == 4
    assert summary["threshold_zero_correct"] == 8
    assert summary["original_smoke_minus_two_correct"] == 1


def test_invalid_coverage_and_scores_fail_closed():
    jobs = diagnostic.synthetic_jobs()
    with pytest.raises(ValueError, match="coverage"):
        diagnostic.summarize(jobs, [])
    scores = [{"item_id": job["item_id"], "score": 1.0} for job in jobs]
    scores[0]["score"] = float("nan")
    with pytest.raises(ValueError, match="score"):
        diagnostic.summarize(jobs, scores)
