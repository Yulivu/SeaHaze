import pytest

from scripts.s10_analyze_t_extra import analyze


def test_extra_t_results_require_matching_ids_and_do_not_emit_text():
    def row(base, group):
        return {"info": {"base_id": base}, "points": [{"arrangement": group,
                "scores": {"full": [0, 1], "amp|det|1.0": [1, 0]}}]}

    rules = [row(str(i), "modify") for i in range(60)]
    ku = [row("q", None)]
    ledgers = [{"base_id": "q", "ledger": "new", "current_answer": "new", "stale_answer": "old"}]
    result = analyze(rules, ku, ku, ku, ledgers, {str(i) for i in range(60)}, {"q"})
    assert result["oracle"]["ledger_copy"] == {"n": 1, "current_phrase_present": 1, "stale_phrase_absent": 1}
    assert result["oracle"]["ledger_full_plus_fallback_amp_det_1"]["stale"]["errors"] == 0
    assert "new" not in str(result)
    with pytest.raises(ValueError, match="knowledge-update result IDs"):
        analyze(rules, ku, [], ku, ledgers, {str(i) for i in range(60)}, {"q"})
