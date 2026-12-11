import pytest

from seahaze.reset.p12_conditional import split_ids, summarize


def test_conditional_third_never_fabricates_missing_votes():
    def job(name, operation="revoke"):
        return {"item_id": name, "dataset": "dev", "operation": operation, "target": 1,
                "r_count": 2, "candidate_types": ["T1", "T2"], "reset_type": "T1", "ambiguity": "L0"}
    jobs = [job("both_correct"), job("both_wrong"), job("split"), job("mention", "mention"), job("invalid")]
    qwen = {"both_correct": 1, "both_wrong": 2, "split": 1, "mention": 0, "invalid": None}
    gemma = {"both_correct": 1, "both_wrong": 2, "split": 2, "mention": 1, "invalid": 1}
    assert split_ids(jobs, qwen, gemma) == {"split", "mention", "invalid"}
    third = {"split": 2, "mention": 0, "invalid": None}
    decisions, report = summarize(jobs, qwen, gemma, third)
    assert decisions == {"both_correct": True, "both_wrong": False, "split": False,
                         "mention": True, "invalid": False}
    assert report["confusion"]["dev|T1|T2"] == 2
    assert report["groups"]["dev|all"]["third_judged"] == 3
    with pytest.raises(ValueError, match="exactly"):
        summarize(jobs, qwen, gemma, {**third, "both_correct": 1})


@pytest.mark.parametrize("bad_vote", [True, False, -1, 3, "1"])
def test_split_routing_rejects_invalid_first_stage_votes(bad_vote):
    jobs = [{"item_id": "a", "operation": "revoke", "target": 1, "r_count": 2}]
    with pytest.raises(ValueError, match="first-stage vote"):
        split_ids(jobs, {"a": bad_vote}, {"a": 1})


@pytest.mark.parametrize("changes", [
    {"operation": "keep"}, {"target": 0}, {"target": True}, {"target": 3},
    {"r_count": 0}, {"r_count": True},
])
def test_split_routing_rejects_invalid_truth_metadata(changes):
    job = {"item_id": "a", "operation": "revoke", "target": 1, "r_count": 2, **changes}
    with pytest.raises(ValueError, match="truth metadata"):
        split_ids([job], {"a": 1}, {"a": 1})
