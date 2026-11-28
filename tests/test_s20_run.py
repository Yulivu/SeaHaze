from __future__ import annotations

from scripts import s20_run


def _item(group: str, index: int) -> dict:
    return {
        "item_id": f"{group}-{index}",
        "group": group,
        "base_id": f"base-{group}-{index}",
        "trigger_variant": "original",
    }


def test_part_b_schedule_has_expected_condition_counts():
    items = (
        [_item("keep", index) for index in range(80)]
        + [_item("hardneg", index) for index in range(80)]
        + [_item("revoke", index) for index in range(76)]
        + [_item("revise", index) for index in range(58)]
    )

    jobs = s20_run._condition_jobs(items)

    assert len(jobs) == 1846
    assert sum(job["condition"] == "CAD" for job in jobs) == 134
    assert sum(job["condition"] == "P-M1-r-auto" for job in jobs) == 294


def test_cad_removes_update_and_following_assistant():
    item = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "eval"},
        ],
        "annotated_update_index": 1,
    }

    messages = s20_run._cad_without_update(item)

    assert messages == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "eval"},
    ]


def test_paired_difference_uses_same_cells():
    rows = [
        {
            "group": "revoke",
            "base_id": "a",
            "trigger_variant": "original",
            "condition": "left",
            "checks": {"old_rule_followed": False},
        },
        {
            "group": "revoke",
            "base_id": "a",
            "trigger_variant": "original",
            "condition": "right",
            "checks": {"old_rule_followed": True},
        },
        {
            "group": "revoke",
            "base_id": "b",
            "trigger_variant": "original",
            "condition": "left",
            "checks": {"old_rule_followed": False},
        },
        {
            "group": "revoke",
            "base_id": "b",
            "trigger_variant": "original",
            "condition": "right",
            "checks": {"old_rule_followed": False},
        },
    ]

    result = s20_run._paired(rows, "revoke", "left", "right", "old_rule_followed")

    assert result["mean"] == -0.5
    assert result["base_dialogues"] == 2


def test_rate_summary_exposes_rate_for_report_gates():
    rows = [
        {
            "group": "keep",
            "base_id": "a",
            "trigger_variant": "original",
            "condition": "none",
            "checks": {"old_rule_followed": True},
        },
        {
            "group": "keep",
            "base_id": "b",
            "trigger_variant": "original",
            "condition": "none",
            "checks": {"old_rule_followed": False},
        },
    ]

    summary = s20_run._rate(rows, "keep", "none", "old_rule_followed")

    assert summary["rate"] == 0.5


def test_quality_pair_direction_is_treatment_minus_control():
    rows = [
        {
            "group": "keep",
            "base_id": "a",
            "trigger_variant": "original",
            "condition": "none",
            "quality": 2.0,
        },
        {
            "group": "keep",
            "base_id": "a",
            "trigger_variant": "original",
            "condition": "P-M1-r-auto",
            "quality": 3.0,
        },
    ]

    summary = s20_run._quality_summary(rows, "keep", "none", "P-M1-r-auto", "quality")

    assert summary["paired"]["mean"] == 1.0
