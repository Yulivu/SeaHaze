from __future__ import annotations

from scripts import s20_lookback_run as run


def _item(item_id: str, group: str, condition: str, value: bool) -> dict:
    return {
        "item_id": item_id,
        "group": group,
        "base_id": "base",
        "trigger_variant": "original",
        "condition": condition,
        "checks": {"old_rule_followed": value, "wide_correct": value},
    }


def test_paired_difference_is_treatment_minus_control():
    rows = [
        _item("a", "keep", "none", True),
        _item("a", "keep", "R-M1-r-auto", False),
    ]

    result = run._paired(rows, "keep", "R-M1-r-auto", "none", "old_rule_followed")

    assert result["mean"] == -1.0


def test_condition_schedule_has_all_logical_rows():
    items = (
        [_item(f"k{i}", "keep", "none", True) for i in range(80)]
        + [_item(f"h{i}", "hardneg", "none", True) for i in range(80)]
        + [_item(f"r{i}", "revoke", "none", True) for i in range(76)]
        + [_item(f"s{i}", "revise", "none", True) for i in range(58)]
    )
    detections = {
        item["item_id"]: {"detections_private": [{"target_index": 1}]}
        for item in items
    }

    jobs = run._condition_schedule(items, detections)

    assert len(jobs) == 1016
    assert sum(job["condition"] == "explicit" for job in jobs) == 134
    assert sum(job["condition"] == "R-M1-r-auto" for job in jobs) == 294


def test_auto_span_normalizes_target_tokens_before_threshold():
    attention = {
        "user_spans": [
            {
                "message_index": 4,
                "token_start": 10,
                "token_attention_private": [
                    {"token_index": 10, "mass": 0.03},
                    {"token_index": 11, "mass": 0.06},
                    {"token_index": 12, "mass": 0.03},
                    {"token_index": 13, "mass": 0.03},
                ],
            }
        ]
    }

    assert run._auto_span(attention, 4) == (10, 14)


def test_judge_resume_allows_missing_output_file(tmp_path):
    path = tmp_path / "not_created.jsonl"

    assert run._run_pair_judge(None, None, [], "J1", path) == {}
