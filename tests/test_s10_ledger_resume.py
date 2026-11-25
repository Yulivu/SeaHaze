import pytest

from scripts.s10_build_t_ledger import _append_verified, select_questions
from seahaze.constants import SOURCE_LONGMEM_ORACLE
from seahaze.schema import Question


def test_ledger_jsonl_resume_preserves_prefix_and_rejects_partial(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"base_id":"a"}\n', encoding="utf-8")
    prefix = path.read_bytes()
    _append_verified(path, [{"base_id": "a"}, {"base_id": "b"}])
    assert path.read_bytes().startswith(prefix)
    saved = path.read_bytes()
    _append_verified(path, [{"base_id": "a"}, {"base_id": "b"}])
    assert path.read_bytes() == saved
    with pytest.raises(ValueError, match="refusing to overwrite"):
        _append_verified(path, [{"base_id": "c"}])
    path.write_text('{"base_id":', encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete final line"):
        _append_verified(path, [{"base_id": "a"}])
    assert path.read_text(encoding="utf-8") == '{"base_id":'


def test_ledger_selects_only_stage_a_effective_knowledge_questions():
    questions = [Question(str(i), SOURCE_LONGMEM_ORACLE, "q", "new", "s", [], [], stale_answer="old")
                 for i in range(3)]
    summary = {"sources": {SOURCE_LONGMEM_ORACLE: {"effective_ids": ["0", "2"]}}}
    assert [q.question_id for q in select_questions(questions, SOURCE_LONGMEM_ORACLE, summary)] == ["0", "2"]
    with pytest.raises(ValueError, match="summary required"):
        select_questions(questions, SOURCE_LONGMEM_ORACLE, None)
