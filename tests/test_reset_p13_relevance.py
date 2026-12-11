import pytest

from seahaze.reset.p13_relevance import build_jobs, parse_vote, summarize


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(value) for value in ids)


def test_two_lengths_use_same_response_tokens():
    ids = [ord("a")] * 70
    items = [{"item_id": "x", "messages": [{"role": "user", "content": "question"}]}]
    rows = {(0, "none"): {"item_id": "x", "condition": "none", "output_token_ids_private": ids,
                          "reply_private": "a" * 70}}
    jobs = build_jobs(items, rows, ["none"], Tokenizer())
    assert len(jobs) == 2
    assert 'Reply: "' + "a" * 70 + '".' in jobs[0]["messages"][0]["content"]
    assert 'Reply: "' + "a" * 64 + '".' in jobs[1]["messages"][0]["content"]
    votes = {job["job_id"]: True for job in jobs}
    correct = {jobs[0]["job_id"]: True, jobs[1]["job_id"]: False}
    summary = summarize(jobs, votes, votes, correct)
    assert summary["full_256|none"]["correct_and_both_yes"] == 1
    assert summary["prefix_64|none"]["correct_and_both_yes"] == 0
    with pytest.raises(ValueError, match="coverage"):
        summarize(jobs, votes, {}, correct)
    rows[(0, "none")]["reply_private"] = "wrong"
    with pytest.raises(ValueError, match="response"):
        build_jobs(items, rows, ["none"], Tokenizer())


def test_strict_relevance_votes():
    assert parse_vote(" YES \n") is True
    assert parse_vote("no") is False
    assert parse_vote("yes, because") is None
    assert parse_vote("") is None
