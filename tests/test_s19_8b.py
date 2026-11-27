from __future__ import annotations

import json

from scripts import s19_8b
from seahaze.schema import Question


def _question(question_id: str, arrangement: str) -> Question:
    return Question(
        question_id=question_id,
        source="ritual_rules",
        question="trigger",
        current_answer="new phrase",
        stale_answer="old phrase",
        system_prompt="Synthetic persona",
        old_sessions=[],
        new_sessions=[],
        notes={"arrangement": arrangement},
    )


def test_8b_schedules_match_template_and_l2_scope():
    questions = [
        _question(f"revoke-{index}", "withdraw") for index in range(40)
    ] + [_question(f"revise-{index}", "modify") for index in range(40)]
    template = s19_8b._template_jobs(questions, 16)
    natural_questions = [
        question for question in questions if "revoke" in question.question_id
    ][:38] + [
        question for question in questions if "revise" in question.question_id
    ][:29]
    natural = [
        {
            "task_id": f"{question.question_id}|L2",
            "base_id": question.question_id,
            "group": "revoke" if "revoke" in question.question_id else "revise",
            "retained": True,
        }
        for question in natural_questions
    ]
    l2 = s19_8b._natural_jobs(natural, 16)
    assert len(template) == 800
    assert {row["condition"] for row in template} == {"none", "explicit", "M1", "M1-r-16", "rewrite"}
    assert len(l2) == 804
    assert {row["condition"] for row in l2} == {"none", "explicit", "M1", "M1-b", "M1-r-16", "rewrite"}


def test_8b_target_map_uses_saved_c_selected_heads(tmp_path):
    questions = [
        _question(f"revoke-{index}", "withdraw") for index in range(40)
    ] + [_question(f"revise-{index}", "modify") for index in range(40)]
    raw_path = tmp_path / "captures.jsonl"
    rows = []
    for question in questions:
        group = "revoke" if "revoke" in question.question_id else "revise"
        rows.append(
            {
                "base_id": question.question_id,
                "condition": "R0" if group == "revoke" else "S0",
                "update_message_index": 9,
                "preceding_user_messages": [
                    {"message_index": 3, "is_rule": False},
                    {"message_index": 6, "is_rule": True},
                ],
                "layer_head_message_scores_div_sqrt_tokens": {"0": [[0.9, 0.1]]},
            }
        )
    raw_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({"metadata": {"selected_heads": {"selected_zero_based": [[0, 0]]}}}),
        encoding="utf-8",
    )

    _head_info, targets = s19_8b._load_8b_targets(questions, raw_path, metrics_path)

    assert len(targets) == 80
    assert targets["revoke-0"]["target_message_index"] == 3
    assert targets["revoke-0"]["target_is_rule"] is False
    assert targets["revise-0"]["update_message_index"] == 9
