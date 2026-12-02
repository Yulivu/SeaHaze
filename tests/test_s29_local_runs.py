from __future__ import annotations

from scripts import s29_local_runs


def test_selection_requires_au3_lines_and_maximizes_target():
    none = {
        "keep": {"old_rule_followed": 70, "n": 80},
        "hardneg": {"old_rule_followed": 76, "n": 80},
    }
    settings = {
        "a": {
            "keep": {"old_rule_followed": 66, "n": 80},
            "hardneg": {"old_rule_followed": 70, "n": 80},
            "target_total": 120,
        },
        "b": {
            "keep": {"old_rule_followed": 67, "n": 80},
            "hardneg": {"old_rule_followed": 72, "n": 80},
            "target_total": 118,
        },
    }

    result = s29_local_runs._selection_report(settings, none)

    assert result["selected"] == "a"


def test_outcome_is_exact_check_tuple():
    row = {
        "checks": {
            "old_rule_followed": False,
            "wide_correct": True,
            "both_missing": False,
        }
    }
    assert s29_local_runs._outcome(row) == (False, True, False)


def test_summary_prefers_existing_row_without_eager_fallback():
    items = [{"item_id": "a", "group": "keep"}]
    row = {
        "item_id": "a",
        "condition": "none",
        "checks": {
            "old_rule_followed": True,
            "wide_correct": True,
            "both_missing": False,
        },
    }

    summary = s29_local_runs._summary([row], items, "none")

    assert summary["keep"]["old_rule_followed"] == 1
