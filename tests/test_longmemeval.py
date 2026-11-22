from __future__ import annotations

import json

from seahaze.data import build_longmemeval_questions


def _record(question_id: str, dates: list[str], sessions: list[list[dict[str, object]]]):
    return {
        "question_id": question_id,
        "question_type": "knowledge-update",
        "question": "Where does the user live?",
        "answer": "Boston",
        "question_date": "2025/03/03 (Mon) 12:00",
        "haystack_dates": dates,
        "haystack_session_ids": [f"s{index}" for index in range(len(dates))],
        "haystack_sessions": sessions,
        "answer_session_ids": ["s1"],
    }


def test_longmemeval_split_uses_last_evidence_session(tmp_path):
    first = [{"role": "user", "content": "I live in Seattle.", "has_answer": True}]
    evidence = [{"role": "user", "content": "I moved to Boston.", "has_answer": True}]
    later = [{"role": "assistant", "content": "Noted."}]
    oracle_record = _record(
        "q1",
        ["2025/01/01", "2025/02/01"],
        [first, evidence],
    )
    s_record = _record(
        "q1",
        ["2024/12/01", "2025/01/01", "2025/02/01", "2025/03/01"],
        [later, first, evidence, later],
    )
    oracle_path = tmp_path / "oracle.json"
    s_path = tmp_path / "s.json"
    oracle_path.write_text(json.dumps([oracle_record]), encoding="utf-8")
    s_path.write_text(json.dumps([s_record]), encoding="utf-8")
    questions = build_longmemeval_questions(
        oracle_path,
        s_path,
        token_count=lambda text: len(text.split()),
    )
    assert len(questions) == 2
    oracle = questions[0]
    assert len(oracle.old_sessions) == 1
    assert len(oracle.new_sessions) == 1
    assert oracle.old_sessions[0].messages[0].content == "I live in Seattle."
    assert oracle.new_sessions[0].messages[0].content == "I moved to Boston."
    assert questions[1].source == "knowledge_update_distractor"
