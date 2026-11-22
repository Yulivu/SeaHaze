from __future__ import annotations

import json

from seahaze.data import select_refusal_records
from seahaze.refusal import selected_pippa_indices


def test_refusal_records_exclude_selected_pippa_records(tmp_path):
    path = tmp_path / "pippa.jsonl"
    rows = [
        {
            "bot_name": f"bot-{index}",
            "conversation": [{"message": f"message-{index}", "is_human": True}],
        }
        for index in range(5)
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    selected = select_refusal_records(path, {1, 3}, limit=2)
    assert [row["_selection_index"] for row in selected] == [0, 2]


def test_refusal_selection_reads_preparation_sidecar(tmp_path):
    report = tmp_path / "questions.preparation.json"
    report.write_text(
        json.dumps(
            [
                {
                    "source": "pippa_state",
                    "details": {"selected_source_indices": [2, 4, 7]},
                }
            ]
        ),
        encoding="utf-8",
    )
    assert selected_pippa_indices([], report_path=report) == {2, 4, 7}
