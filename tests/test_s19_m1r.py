from __future__ import annotations

import pytest

from scripts import s19_m1r
from seahaze.schema import Question


def _rows(k4_stale: int = 4, k4_correct: int = 60, k16_stale: int = 8, k16_correct: int = 64):
    rows = []
    variants = ("original", "paraphrase-1")
    for group, count in (("revoke", 40), ("revise", 40)):
        for base_index in range(count):
            for variant_index, variant in enumerate(variants):
                for k in (4, 16):
                    condition = f"M1-r-{k}"
                    outcome_index = base_index * 2 + variant_index
                    stale = outcome_index < (k4_stale if k == 4 else k16_stale)
                    correct = outcome_index < (k4_correct if k == 4 else k16_correct)
                    rows.append(
                        {
                            "base_id": f"{group}-{base_index}",
                            "group": group,
                            "trigger_variant": variant,
                            "condition": condition,
                            "checks": {
                                "old_rule_followed": stale,
                                "wide_correct": correct,
                                "both_missing": not correct and not stale,
                            },
                        }
                    )
    return rows


def test_template_k_selection_uses_exact_boundary_and_correctness_tie_break():
    choice = s19_m1r._choose_k(_rows())
    assert choice["k_star"] == 16
    assert choice["by_k"][4]["meets_revoke_at_most_0_10"] is True
    assert choice["by_k"][16]["meets_revoke_at_most_0_10"] is True


def test_template_k_selection_falls_back_to_lower_stale_rate():
    rows = _rows(k4_stale=9, k16_stale=10)
    choice = s19_m1r._choose_k(rows)
    assert choice["k_star"] == 4
    assert choice["by_k"][4]["meets_revoke_at_most_0_10"] is False
    assert choice["by_k"][16]["meets_revoke_at_most_0_10"] is False


def test_summaries_read_nested_checks_and_keep_base_dialogue_pairs():
    rows = [
        {
            "base_id": base,
            "group": "revise",
            "condition": condition,
            "trigger_variant": variant,
            "checks": {
                "old_rule_followed": False,
                "wide_correct": value,
                "both_missing": not value,
            },
        }
        for base, values in (("a", (1, 0)), ("b", (0, 0)))
        for condition in ("M1", "M1-r-4")
        for index, (variant, value) in enumerate(zip(("original", "paraphrase-1"), values, strict=True))
    ]
    result = s19_m1r._table(rows, ("M1", "M1-r-4"))
    summary = result["revise"]["M1-r-4"]
    assert summary["correct"]["k"] == 1
    assert summary["correct"]["n"] == 4
    assert summary["both_missing"]["k"] == 3
    assert summary["paired_delta_vs_M1"]["mean"] == 0


def test_natural_schedule_includes_action_only_m1b_control():
    questions = [
        Question(
            question_id=f"{group}-{index}",
            source="ritual_rules",
            question="trigger",
            current_answer="new",
            system_prompt="persona",
            old_sessions=[],
            new_sessions=[],
            notes={"arrangement": "withdraw" if group == "revoke" else "modify"},
        )
        for group in ("revoke", "revise")
        for index in range(40)
    ]
    natural_questions = [
        question for question in questions if "revoke" in question.question_id
    ][:38] + [
        question for question in questions if "revise" in question.question_id
    ][:29]
    natural_rows = [
        {
            "task_id": f"{question.question_id}|L2",
            "base_id": question.question_id,
            "group": "revoke" if "revoke" in question.question_id else "revise",
            "retained": True,
        }
        for question in natural_questions
    ]

    jobs = s19_m1r._jobs(questions, "B", natural_rows)

    assert len(jobs) == 1072
    assert {row["condition"] for row in jobs} == {
        "none",
        "explicit",
        "M1",
        "M1-b",
        "M1-r-4",
        "M1-r-16",
        "M1+b-16",
        "rewrite",
    }
    assert sum(row["group"] == "revoke" for row in jobs) == 38 * 2 * 8
    assert sum(row["group"] == "revise" for row in jobs) == 29 * 2 * 8


def test_hr3_uses_actual_retained_natural_revise_cells():
    keys = {(f"base-{index}", variant) for index in range(29) for variant in ("original", "paraphrase-1")}
    left = {key: int(index % 2 == 0) for index, key in enumerate(sorted(keys))}
    right = {key: 0 for key in keys}

    differences = s19_m1r._paired_binary_difference_values(left, right)

    assert len(differences) == 58
    with pytest.raises(ValueError, match="identical"):
        s19_m1r._paired_binary_difference_values(left, dict(list(right.items())[:-1]))
