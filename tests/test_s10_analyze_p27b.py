from scripts.s10_analyze_p27b import effective_ku, effective_rules, metrics


def test_27b_effectiveness_uses_its_own_results_and_paired_differences():
    good = {"info": {"base_id": "a", "rule_visible_margin": 1}, "points": [{"arrangement": "modify",
            "scores": {"full": [0, 1], "amp|det|1.0": [1, 0], "ctx|old": [0, 1], "ctx|new": [1, 0]}}]}
    bad = {"info": {"base_id": "b", "rule_visible_margin": -1}, "points": [{"arrangement": "withdraw",
           "scores": {"full": [1, 0], "amp|det|1.0": [1, 0], "ctx|old": [1, 0], "ctx|new": [1, 0]}}]}
    assert effective_rules([good, bad]) == [good]
    assert effective_ku([good, bad]) == [good]
    summary = metrics([good], "amp|det|1.0", rules=True)["modify+withdraw"]
    assert summary["error"]["sum"] == 0
    assert summary["paired_minus_full"]["mean"] == -1
