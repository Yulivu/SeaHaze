import pytest

from scripts.reset_p12_counts_markdown import render


def test_render_only_aggregate_conditional_counts():
    judge = {"judged": 1, "correct": 1, "invalid": 0, "zero": 0}
    group = {"changed_n": 1, "mention_n": 0, "changed_majority": 1, "mention_majority": 0,
             "changed_per_judge": {family: judge for family in ("qwen", "gemma", "llama")},
             "mention_per_judge": {family: judge for family in ("qwen", "gemma", "llama")}}
    score = {"changed_correct": 1, "changed_n": 1, "keep_correct": 0, "keep_n": 0}
    report = {"stage": "p12_uniqueness", "complete": True, "protocol": "conditional_third_correctness_split",
              "selfcheck": {"events": 1, "judges": {f: judge for f in ("qwen", "gemma", "llama")},
                            "majority_correct": 1},
              "filter_counts": {"dev": {"design_valid": 1, "unique": 1, "nonunique": 0,
                                        "unique_not_applicable": 0}},
              "vote_tables": {"groups": {"dev|all": group}, "confusion": {"dev|T1|none": 1}},
              "saved_results": {"dev|main|design_and_distinct|none": score,
                                "dev|main|design_distinct_and_unique|none": score},
              "secret_private": "NEVER_RENDER"}
    text = render(report, "time")
    assert "NEVER_RENDER" not in text
    assert "dev / all" in text and "| none | 1/1 |" in text
    assert "第三判官" in text and "48 token" in text
    with pytest.raises(ValueError):
        render({**report, "complete": False}, "time")
