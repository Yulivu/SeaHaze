import pytest

from scripts.reset_behavior_coordinator import make_jobs


class Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(token) for token in ids)


def test_jobs_include_each_view_and_independent_reply():
    item = {"item_id": "x", "base_id": "b", "reset_type": "T1", "operation": "keep",
            "truth_events": [], "messages": [{"role": "user", "content": "question"}]}
    rows = {(0, "none"): {"output_token_ids_private": [65] * 65, "reply_private": "A" * 65},
            (0, "v4-given"): {"output_token_ids_private": [66], "reply_private": "B"}}
    jobs = make_jobs([item], rows, Tokenizer())
    assert [(job["condition"], job["view"]) for job in jobs] == [
        ("none", "full_256"), ("none", "prefix_64"),
        ("v4-given", "full_256"), ("v4-given", "prefix_64")]
    assert len({job["job_id"] for job in jobs}) == 4
    assert '"' + "A" * 65 + '"' in jobs[0]["messages"][0]["content"]
    assert '"' + "A" * 64 + '"' in jobs[1]["messages"][0]["content"]
    rows[0, "v4-given"]["reply_private"] = "wrong"
    with pytest.raises(ValueError, match="token mismatch"):
        make_jobs([item], rows, Tokenizer())


def test_alternative_conditions_are_explicit():
    item = {"item_id": "x", "base_id": "b", "reset_type": "T1", "operation": "keep",
            "truth_events": [], "messages": [{"role": "user", "content": "question"}]}
    rows = {(0, "v4-selected"): {"output_token_ids_private": [65], "reply_private": "A"},
            (0, "CICM-selected"): {"output_token_ids_private": [66], "reply_private": "B"}}
    jobs = make_jobs([item], rows, Tokenizer(), conditions=("v4-selected", "CICM-selected"))
    assert [job["condition"] for job in jobs] == ["v4-selected", "v4-selected", "CICM-selected", "CICM-selected"]
