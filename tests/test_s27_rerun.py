from __future__ import annotations

from scripts import s27_rerun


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
