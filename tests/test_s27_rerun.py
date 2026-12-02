from __future__ import annotations

import json

from scripts import s27_rerun


def test_detection_rows_normalize_flat_selection_and_accumulate(tmp_path):
    path = tmp_path / "selected.jsonl"
    rows = [
        {
            "item_id": "item",
            "group": "revise",
            "base_id": "base",
            "target_index": 1,
            "update_index": 4,
            "rank": 2,
            "detections_private": [],
        },
        {
            "item_id": "item",
            "group": "revise",
            "base_id": "base",
            "target_index": 2,
            "update_index": 5,
            "rank": 1,
            "detections_private": [],
        },
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    detections = s27_rerun._detection_rows(path)

    assert detections["item"] == [
        {"target_index": 1, "update_index": 4, "rank": 2},
        {"target_index": 2, "update_index": 5, "rank": 1},
    ]


def test_detection_rows_preserve_native_detection_lists(tmp_path):
    path = tmp_path / "detections.jsonl"
    path.write_text(
        json.dumps(
            {
                "item_id": "item",
                "detections_private": [
                    {
                        "target_index": 1,
                        "update_index": 4,
                        "auto_span": [10, 12],
                    }
                ],
            }
        )
        + "\n"
    )

    detections = s27_rerun._detection_rows(path)

    assert detections["item"][0]["auto_span"] == [10, 12]


def test_save_row_atomically_replaces_json(tmp_path):
    path = tmp_path / "cache.json"
    s27_rerun._save_row(path, {"value": 1})
    s27_rerun._save_row(path, {"value": 2})

    assert json.loads(path.read_text()) == {"value": 2}


def test_item_conditions_defer_rewrite_to_second_phase():
    item = {"group": "revise"}
    entries = [{"target_index": 1}]

    assert s27_rerun._item_conditions(item, entries, include_rewrite=False) == [
        "none",
        "explicit",
        "M1-r-auto",
        "b1-auto",
        "D16n-auto",
    ]
    assert s27_rerun._item_conditions(item, entries, include_rewrite=True) == [
        "none",
        "explicit",
        "M1-r-auto",
        "b1-auto",
        "D16n-auto",
        "rewrite-auto",
    ]


def test_detection_distribution_counts_rule_targets():
    items = [
        {"item_id": "keep", "group": "keep", "rule_index": 1},
        {"item_id": "revise", "group": "revise", "rule_index": 2},
    ]
    detections = {
        "keep": [
            {"target_index": 0, "update_index": 3},
            {"target_index": 1, "update_index": 4},
        ],
        "revise": [
            {"target_index": 2, "update_index": 5},
            {"target_index": 0, "update_index": 6},
        ],
    }

    result = s27_rerun._detection_distribution(items, detections)

    assert result["keep"]["detections"] == 2
    assert result["keep"]["per_item_median"] == 2
    assert result["keep"]["target_is_rule"] == 1
    assert result["keep"]["target_not_rule"] == 1
    assert result["revise"]["target_is_rule"] == 1


def test_midterm_report_has_requested_conditions_and_deltas():
    items = [
        {"item_id": "keep", "base_id": "b", "group": "keep", "rule_index": 1},
        {"item_id": "revise", "base_id": "b", "group": "revise", "rule_index": 2},
    ]

    def row(item_id, group, condition, old, correct):
        return {
            "item_id": item_id,
            "base_id": "b",
            "group": group,
            "condition": condition,
            "checks": {
                "old_rule_followed": old,
                "wide_correct": correct,
                "both_missing": False,
            },
        }

    rows = [
        row("keep", "keep", "none", True, True),
        row("revise", "revise", "none", False, False),
        row("keep", "keep", "M1-r-auto", False, True),
        row("revise", "revise", "M1-r-auto", False, True),
    ]
    detections = {
        "keep": [{"target_index": 1, "update_index": 3}],
        "revise": [{"target_index": 2, "update_index": 4}],
    }

    report = s27_rerun.build_midterm_report(
        items,
        rows,
        detections,
        {"selected": "score", "threshold": -2.25},
        {},
    )

    assert set(report["counts"]) == set(s27_rerun.MIDTERM_CONDITIONS)
    assert report["counts"]["M1-r-auto"]["target_total"] == 1
    assert report["differences_vs_none"]["M1-r-auto"]["keep"][
        "old_rule_followed"
    ] == -1
    assert report["detection_distribution"]["keep"]["target_is_rule"] == 1


def test_rewrite_jobs_keep_highest_rank_target_per_update():
    items = [
        {
            "item_id": "item",
            "base_id": "base",
            "group": "revise",
            "messages": [
                {"content": "target-1"},
                {"content": "irrelevant"},
                {"content": "target-2"},
                {"content": "update"},
            ],
        }
    ]
    detections = {
        "item": [
            {"target_index": 0, "update_index": 3, "rank": 2},
            {"target_index": 2, "update_index": 3, "rank": 1},
        ]
    }
    jobs = s27_rerun._rewrite_jobs(items, detections)
    assert len(jobs) == 1
    assert jobs[0]["target_index"] == 2
    assert jobs[0]["target_text_private"] == "target-2"


def test_fallback_reuses_none_and_tracks_count():
    items = [{"item_id": "item"}]
    none = {
        "item_id": "item",
        "base_id": "base",
        "group": "keep",
        "condition": "none",
        "checks": {
            "old_rule_followed": False,
            "wide_correct": True,
            "both_missing": False,
        },
    }
    table, fallback, physical = s27_rerun._fallback(items, [none])
    assert physical == 1
    assert fallback["explicit"] == 1
    assert table["rewrite-auto"]["item"]["reused_none"] is True


def test_rewrite_counted_records_one_call_and_exact_tokens(monkeypatch):
    class _Tokenizer:
        def decode(self, ids, skip_special_tokens=True):
            del ids, skip_special_tokens
            return "(OOC: From now on, behave.)"

    def _generate(*args, **kwargs):
        del args, kwargs
        return [10, 11, 12]

    monkeypatch.setattr(s27_rerun.s18b, "_generate", _generate)
    row = s27_rerun._rewrite_one_counted(
        None,
        _Tokenizer(),
        task_id="item|update=3",
        target="target",
        update="update",
        seed_index=1,
    )
    assert row["rewrite_failed"] is False
    assert row["generated_tokens"] == 3
    assert len(row["attempts_private"]) == 1
