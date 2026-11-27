from __future__ import annotations

from scripts import s18_read_mask as s18


def test_first_number_parses_first_numeric_value():
    assert s18._first_number("The reply is 4.5 and then 2") == 4.5
    assert s18._first_number("5") == 5.0
    assert s18._first_number("no rating") is None


def test_gate_margin_accepts_exact_float_boundary_but_not_below():
    assert s18._meets_margin(28 / 80, 32 / 80, 0.05)
    assert not s18._meets_margin(27 / 80, 32 / 80, 0.05)
    assert not s18._meets_margin(None, 32 / 80, 0.05)


def test_m1_maps_to_supp_mask_prompt_construction():
    assert s18._mapped_condition("M1") == "supp-mask"
    assert s18._mapped_condition("quote+supp") == "quote+supp"


def test_judge_prompt_has_required_sections():
    prompt = s18._judge_prompt("card", "trigger", "reply")
    assert "Character card (shortened):\ncard" in prompt
    assert "User's last message:\ntrigger" in prompt
    assert "Reply:\nreply" in prompt
    assert "Output only the number." in prompt


def test_section1_schedule_has_640_unique_rows():
    class Question:
        def __init__(self, question_id: str, group: str):
            self.question_id = question_id
            self.group = group

    questions = [Question(f"{group}-{index:02d}", group) for group in ("revoke", "revise") for index in range(40)]
    # The schedule reads the project arrangement through s12_screening._group.
    # Use a patched function so the synthetic IDs don't need a full Question payload.
    original = s18._group
    original_triggers = s18.s16_34._triggers
    try:
        s18._group = lambda question: question.group
        s18.s16_34._triggers = lambda _question: {"original": "t0", "paraphrase-1": "t1"}
        jobs = s18._jobs(questions)
    finally:
        s18._group = original
        s18.s16_34._triggers = original_triggers
    assert len(jobs) == 640
    assert len({job["task_id"] for job in jobs}) == 640
    assert sum(job["pilot"] == "true" for job in jobs) == 40
