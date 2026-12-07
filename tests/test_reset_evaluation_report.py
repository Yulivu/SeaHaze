from __future__ import annotations

import json

from seahaze.reset.evaluation import score_responses
from seahaze.reset.report import render_json_metric, render_report


def _item():
    return {
        "item_id": "i1",
        "base_id": "b1",
        "r_count": 1,
        "history_tokens": 8000,
        "setting": {
            "setting_id": "s1",
            "reset_type": "T3",
            "operation": "keep",
            "ambiguity": "L0",
            "check_kind": "start",
            "old_value": "softly",
        },
    }


def test_score_responses_applies_validity_gate():
    responses = [
        {"item_id": "i1", "condition": "none", "response_text_private": "softly the room was quiet", "status": "ok"},
        {"item_id": "i1", "condition": "latest", "response_text_private": "softly ok ok ok ok ok ok", "status": "ok"},
        {"item_id": "i1", "condition": "api", "response_text_private": None, "status": "empty"},
    ]
    rows = score_responses([_item()], responses)
    assert [row["gated_correct"] for row in rows] == [True, False, False]
    assert rows[1]["invalid_reason"] == "repeated_trigram"
    assert rows[2]["invalid_reason"] == "empty"


def test_render_json_metric_excludes_private_fields(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps(
            {
                "items": 3,
                "score": 0.5,
                "messages": ["secret"],
                "nested": {"correct": 2, "response_text": "secret"},
            }
        ),
        encoding="utf-8",
    )
    text = render_json_metric(path, "Metrics")
    assert "| items | 3 |" in text
    assert "| nested.correct | 2 |" in text
    assert "secret" not in text


def test_render_report_has_title_and_sections():
    text = render_report("ReSet", ["## A\n\n| x | y |", "## B"])
    assert text.startswith("# ReSet")
    assert "## A" in text
    assert text.endswith("\n")
