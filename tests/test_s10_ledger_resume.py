import pytest

from scripts.s10_build_t_ledger import LEDGER_PROMPT, _append_verified, _last_eight, _load_cache, select_questions
from seahaze.constants import SOURCE_LONGMEM_ORACLE
from seahaze.locate import ideal_location
from seahaze.schema import Message, Question, Session


def test_ledger_prompt_matches_supplement():
    assert "replace items that were changed" in LEDGER_PROMPT


def test_ledger_cache_does_not_append_after_incomplete_line(tmp_path):
    path = tmp_path / "cache.jsonl"
    path.write_text('{"key":"a","ledger":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete final cache line"):
        _load_cache(path)
    assert path.read_text(encoding="utf-8") == '{"key":"a","ledger":"b"}'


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


def test_knowledge_last8_remaps_ideal_old_and_new_independently():
    old = Session("old", "", [Message("user", "old", has_answer=True)] +
                  [Message("user", str(i)) for i in range(3)])
    new = Session("new", "", [Message("user", "new", has_answer=True)] +
                  [Message("user", str(i)) for i in range(4)])
    question = Question("id", SOURCE_LONGMEM_ORACLE, "q", "new", "system", [old], [new], stale_answer="old")
    last8 = _last_eight(question, "ledger")
    assert ideal_location(last8) == {"upd": [(0, 3)], "old": []}
    old.messages.pop()
    last8 = _last_eight(question, "ledger")
    assert ideal_location(last8) == {"upd": [(0, 3)], "old": [(0, 0)]}
