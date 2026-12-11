import copy

import pytest

from scripts import reset_p13_changed_report as report
from scripts.reset_p13_backend import CONDITIONS
from seahaze.reset.p13_relevance import build_jobs


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(value) for value in ids)


def sample(monkeypatch):
    def fake_score(item, response, clues):
        return {"item_id": item["item_id"], "base_id": item["base_id"], "condition": response["condition"],
                "operation": "revoke", "reset_type": "T1", "ambiguity": "L0", "r_count": 4,
                "valid": True, "gated_correct": len(response["reply_private"]) > 64, "old_match": False}
    monkeypatch.setattr(report, "_score", fake_score)
    item = {"item_id": "a", "base_id": "base", "messages": [{"role": "user", "content": "question"}]}
    ids = [65 + i % 26 for i in range(70)]
    responses = {(0, condition): {"item_id": "a", "condition": condition, "output_token_ids_private": ids,
                                  "reply_private": Tokenizer().decode(ids, skip_special_tokens=True)}
                 for condition in CONDITIONS}
    jobs = build_jobs([item], responses, CONDITIONS, Tokenizer())
    votes = {family: {i: {"vote": True} for i in range(len(jobs))} for family in ("qwen", "gemma")}
    return item, responses, jobs, votes


def test_two_views_score_same_tokens_and_preserve_unknown(monkeypatch):
    item, responses, jobs, votes = sample(monkeypatch)
    index = next(i for i, job in enumerate(jobs) if job["condition"] == "SA-1" and job["length"] == "prefix_64")
    votes["gemma"][index]["vote"] = None
    scored = report.score_rows([item], responses, jobs, votes, Tokenizer(), [])
    assert all(row["gated_correct"] for row in scored["full_256"])
    assert not any(row["gated_correct"] for row in scored["prefix_64"])
    assert all(row["scored_tokens"] == 64 for row in scored["prefix_64"])
    table = report.summarize(scored["prefix_64"], draws=5)["all"]
    assert table["conditions"]["SA-1"]["relevance_unknown"] == 1
    assert table["paired"]["SA-1 minus none"]["both_relevant"] is None


def test_rejects_stale_jobs_missing_votes_and_bad_coverage(monkeypatch):
    item, responses, jobs, votes = sample(monkeypatch)
    bad_jobs = copy.deepcopy(jobs)
    bad_jobs[0]["messages"][0]["content"] = "different"
    with pytest.raises(ValueError, match="differ"):
        report.score_rows([item], responses, bad_jobs, votes, Tokenizer(), [])
    del votes["qwen"][0]
    with pytest.raises(ValueError, match="coverage"):
        report.score_rows([item], responses, jobs, votes, Tokenizer(), [])
