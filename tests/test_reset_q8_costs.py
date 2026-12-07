import json

from scripts.reset_q8_costs import summarize


def test_summarize_counts_copy_and_offline_calls(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {
            "item_id": "a",
            "condition": "none",
            "output_tokens": 4,
            "input_tokens": 100,
        },
        {
            "item_id": "b",
            "condition": "none",
            "output_token_ids_private": [1, 2, 3],
            "copied_from": "none",
        },
        {
            "item_id": "a",
            "condition": "ledger",
            "output_tokens": 5,
            "ledger_calls": 7,
            "ledger_input_tokens": 70,
            "ledger_output_tokens": 14,
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    items = [
        {"item_id": "a", "history_tokens": 200},
        {"item_id": "b", "history_tokens": 300},
    ]

    report = summarize(items, [("saved", path)])

    assert report["none"]["answer_model_calls"]["total"] == 1
    assert report["none"]["prefill_tokens"]["total"] == 400
    assert report["ledger"]["offline_calls"]["total"] == 7
