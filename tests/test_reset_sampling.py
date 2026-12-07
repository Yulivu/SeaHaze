from __future__ import annotations

import pytest

from seahaze.reset.sampling import (
    DialogueStats,
    eligible_dialogue,
    make_s1_jobs,
    s1_token_estimate,
    select_balanced_by_operation,
    select_demo,
    select_stratified_cells,
    split_dev_sealed,
    stable_bucket,
    stratified_sample,
)


def _items():
    return [
        {
            "item_id": f"{group}-{index}",
            "base_id": f"{group}-{index}",
            "group": group,
            "messages": [{"role": "user", "content": "hello"}],
        }
        for group in ("keep", "hardneg", "revoke", "revise")
        for index in range(40)
    ]


def test_stable_bucket_is_deterministic_and_range_bounded():
    first = stable_bucket("x")
    assert first == stable_bucket("x")
    assert 0 <= first < 1


def test_split_is_deterministic_and_disjoint():
    records = [{"base_id": str(index)} for index in range(100)]
    dev1, sealed1 = split_dev_sealed(records)
    dev2, sealed2 = split_dev_sealed(records)
    assert dev1 == dev2
    assert sealed1 == sealed2
    assert {row["base_id"] for row in dev1}.isdisjoint(row["base_id"] for row in sealed1)


def test_stratified_sample_respects_quotas():
    selected = stratified_sample(
        _items(), group_key="group", quotas={"keep": 3, "revoke": 2}, seed=7
    )
    assert len(selected) == 5
    assert sum(row["group"] == "keep" for row in selected) == 3
    assert sum(row["group"] == "revoke" for row in selected) == 2


def test_stratified_sample_rejects_short_group():
    with pytest.raises(ValueError):
        stratified_sample(_items(), group_key="group", quotas={"keep": 50}, seed=7)


def test_s1_jobs_have_two_conditions_and_latest_prefix():
    jobs = make_s1_jobs(_items()[:1])
    assert [job["condition"] for job in jobs] == ["none", "latest"]
    assert jobs[1]["messages"][0]["role"] == "system"
    assert jobs[1]["messages"][0]["content"].startswith("If the user changes")


def test_s1_token_estimate_counts_jobs():
    jobs = make_s1_jobs(_items()[:2])
    report = s1_token_estimate(jobs)
    assert report["jobs"] == 4
    assert report["estimated_input_tokens"] > 0


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        (DialogueStats(30, 3000, 0.0, 80, 20, False, False), True),
        (DialogueStats(29, 3000, 0.0, 80, 20, False, False), False),
        (DialogueStats(30, 2999, 0.0, 80, 20, False, False), False),
        (DialogueStats(30, 3000, 0.05, 80, 20, False, False), False),
        (DialogueStats(30, 3000, 0.0, 79.9, 20, False, False), False),
        (DialogueStats(30, 3000, 0.0, 80, 19.9, False, False), False),
        (DialogueStats(30, 3000, 0.0, 80, 20, True, False), False),
        (DialogueStats(30, 3000, 0.0, 80, 20, False, True), False),
    ],
)
def test_eligible_dialogue(stats, expected):
    assert eligible_dialogue(stats) is expected


def test_select_demo_balances_type_operation_cells():
    items = [
        {
            "item_id": f"T{type_index}|{operation}|{index}",
            "reset_type": f"T{type_index}",
            "operation": operation,
            "history_tokens": 8000,
        }
        for type_index in range(1, 3)
        for operation in ("keep", "revise")
        for index in range(10)
    ]
    selected = select_demo(items, total=8, seed=4)
    assert len(selected) == 8


def test_select_balanced_by_operation_round_robins_types():
    items = [
        {
            "item_id": f"{operation}|{reset_type}|{index}",
            "operation": operation,
            "reset_type": reset_type,
        }
        for operation in ("keep", "revoke")
        for reset_type in ("T1", "T3", "T6")
        for index in range(5)
    ]
    selected = select_balanced_by_operation(
        items,
        quotas={"keep": 4, "revoke": 5},
        seed=7,
    )
    assert len(selected) == 9
    assert {row["reset_type"] for row in selected if row["operation"] == "keep"} == {"T1", "T3", "T6"}


def test_select_stratified_cells_fills_requested_total():
    items = [
        {
            "item_id": f"{reset_type}|{operation}|{index}",
            "reset_type": reset_type,
            "operation": operation,
        }
        for reset_type in ("T1", "T3")
        for operation in ("keep", "revise")
        for index in range(10)
    ]
    selected = select_stratified_cells(items, total=17, seed=7)
    assert len(selected) == 17
    assert len({row["item_id"] for row in selected}) == 17
