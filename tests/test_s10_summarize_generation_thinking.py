import pytest

from scripts.s10_summarize_generation_thinking import summarize


def test_summary_requires_complete_runs_and_aggregates_without_text():
    generation = [{"base_id": str(i), "arm": arm, "arrangement": ("hold", "modify", "withdraw")[i % 3],
                   "classification": "correct", "full_mean_log_likelihood": -1,
                   "repeated_trigram_share": 0} for i in range(60)
                  for arm in ("full", "amp|det", "sub|det", "both|det", "ada|det")]
    thinking = [{"source": "ritual_rules", "base_id": str(i),
                 "arrangement": ("hold", "modify", "withdraw")[i % 3], "margin": 1, "error": False,
                 "update_mentioned": None if i % 3 == 0 else True, "forced_think_close": False}
                for i in range(60)]
    thinking.append({"source": "knowledge_update_oracle", "base_id": "ku", "margin": -1, "error": True,
                     "update_mentioned": False, "forced_think_close": True})
    result = summarize(generation, thinking, 1)
    assert result["generation"]["full|all"]["n"] == 60
    assert result["thinking"]["ritual_rules|modify+withdraw"]["n"] == 40
    assert result["thinking"]["knowledge_update_oracle|all"]["errors"] == 1
    assert "text" not in result["generation"]["full|all"]
    with pytest.raises(ValueError, match="generation is incomplete"):
        summarize(generation[:-1], thinking, 1)
