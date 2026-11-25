from scripts.s10_analyze_t import detector_metrics, ledger_accuracy, rates


def test_t_rates_detection_and_ledger_copy_are_aggregated():
    rows = [
        {"info": {"ideal_upd": [[2, 0]], "det_upd": [], "ideal_old": [[0, 0]], "det_old": []},
         "points": [{"arrangement": "modify", "scores": {"full": [0, 1]}}]},
        {"info": {"ideal_upd": [[2, 0]], "det_upd": [[2, 0]], "ideal_old": [[0, 0]], "det_old": [[0, 0]]},
         "points": [{"arrangement": "withdraw", "scores": {"full": [1, 0]}}]},
    ]
    assert rates(rows, lambda _: "full")["modify+withdraw"]["errors"] == 1
    assert detector_metrics(rows)["step2"]["recall"] == 0.5
    ledgers = [{"base_id": str(i), "arrangement": "withdraw", "current_answer": "normal",
                "stale_answer": "old phrase", "ledger": "no prior phrase is active"} for i in range(60)]
    result = ledger_accuracy(ledgers)["withdraw"]
    assert result["stale_phrase_absent"] == 60
    assert result["current_phrase_present"] == 0
