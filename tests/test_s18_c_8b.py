from __future__ import annotations

from types import SimpleNamespace

from scripts import s18_c_8b as s18c


def _question(group: str, index: int):
    arrangement = {"revoke": "withdraw", "revise": "modify", "keep": "hold"}[group]
    return SimpleNamespace(question_id=f"{group}-{index:02d}", notes={"arrangement": arrangement})


def test_c_schedule_uses_budget_reduced_conditions():
    questions = [_question(group, index) for group in ("revoke", "revise", "keep") for index in range(40)]
    jobs = s18c._jobs(questions)
    assert len(jobs) == 720
    assert len({job["task_id"] for job in jobs}) == 720
    assert "supp-32" not in s18c.CONDITIONS["revoke"]
    assert {job["condition"] for job in jobs if job["group"] == "keep"} == {"none"}


def test_c_bias_only_applies_to_target_conditions():
    assert s18c._bias({}, "none", {"replace": False}) is None
    assert s18c._bias({}, "explicit", {"replace": False}) is None
