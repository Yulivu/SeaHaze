from scripts.reset_dev3_given_report import aggregate


def test_aggregate_keeps_unknown_distinct_from_negative():
    row = {"condition": "none", "gated_correct": True, "invalid": False, "both_relevant": None}
    counts = aggregate({"full_256": [row]})["full_256"]["none"]
    assert counts == {"items": 1, "correct": 1, "invalid": 0, "both_relevant": 0,
                      "relevance_unknown": 1, "correct_and_relevant": 0}
