from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts import s18_d as s18d


def _question(group: str, index: int):
    arrangement = {"revoke": "withdraw", "revise": "modify", "keep": "hold"}[group]
    return SimpleNamespace(question_id=f"{group}-{index:02d}", notes={"arrangement": arrangement})


def test_d_f_schedule_has_all_groups_and_only_f_condition():
    questions = [_question(group, index) for group in ("revoke", "revise", "keep") for index in range(40)]
    jobs = s18d._jobs(questions)
    assert len(jobs) == 240
    assert len({job["task_id"] for job in jobs}) == 240
    assert {job["condition"] for job in jobs} == {"F"}
    assert {job["group"] for job in jobs} == {"revoke", "revise", "keep"}


def test_d_f_schedule_rejects_incomplete_groups():
    questions = [_question("revoke", index) for index in range(40)]
    with pytest.raises(ValueError, match="40 dialogues per group"):
        s18d._jobs(questions)


def test_d_numeric_summary_bootstraps_dialogue_clusters():
    rows = [
        {"base_id": "a", "value": 1.0},
        {"base_id": "a", "value": 3.0},
        {"base_id": "b", "value": 10.0},
        {"base_id": "b", "value": 12.0},
    ]
    result = s18d._cluster_numeric(rows, "value")
    assert result["n"] == 4
    assert result["base_dialogues"] == 2
    assert result["mean"] == pytest.approx(6.5)
