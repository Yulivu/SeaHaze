from seahaze.reset.list_locator import build_jobs, locate, normalize_option_scores, threshold_for


def test_build_jobs_uses_only_earlier_user_messages():
    messages = ["a", "b", "c", "d"]
    jobs = build_jobs(messages, [0.1, 0.9, 0.5, 0.8], limit=2)
    assert [j["update_index"] for j in jobs] == [1, 2, 3]
    for job in jobs:
        assert all(option["index"] < job["update_index"] for option in job["options"])
        assert "0 if none" in job["messages"][0]["content"]


def test_locate_selects_highest_non_none_confidence():
    messages = ["a", "b", "c"]
    jobs = build_jobs(messages, [0.1, 0.9, 0.2], limit=2)
    scores = [[0.1, 0.9], [0.9, 0.05, 0.05]]
    best = locate(jobs, scores)
    assert best["update_index"] == 2
    assert best["old_index"] == 1
    assert abs(best["confidence"] - 0.95) < 1e-12


def test_option_normalization_and_threshold_tie_break():
    assert normalize_option_scores([1, 1, 2], 2) == [0.25, 0.25, 0.5]
    rows = [
        {"operation": "revise", "r_count": 1, "best": {"confidence": 0.9}},
        {"operation": "revise", "r_count": 1, "best": {"confidence": 0.4}},
        {"operation": "mention", "r_count": 1, "best": {"confidence": 0.2}},
        {"operation": "mention", "r_count": 1, "best": {"confidence": 0.8}},
    ]
    assert threshold_for(rows) == 0.9
