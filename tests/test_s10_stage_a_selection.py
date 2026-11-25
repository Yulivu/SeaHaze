from types import SimpleNamespace

import pytest

from scripts.s10_run import stage_a_effective_questions


def test_stage_a_selection_preserves_input_order():
    questions = [SimpleNamespace(question_id=name) for name in ("a", "b", "c")]
    summary = {"sources": {"s": {"effective_ids": ["c", "a"]}}}
    assert [q.question_id for q in stage_a_effective_questions(questions, "s", summary)] == ["a", "c"]


@pytest.mark.parametrize("ids", [[], ["a", "a"], ["missing"]])
def test_stage_a_selection_rejects_missing_or_duplicate_ids(ids):
    questions = [SimpleNamespace(question_id="a")]
    with pytest.raises(ValueError):
        stage_a_effective_questions(questions, "s", {"sources": {"s": {"effective_ids": ids}}})


def test_stage_a_selection_rejects_duplicate_questions():
    questions = [SimpleNamespace(question_id="a"), SimpleNamespace(question_id="a")]
    with pytest.raises(ValueError):
        stage_a_effective_questions(questions, "s", {"sources": {"s": {"effective_ids": ["a"]}}})
