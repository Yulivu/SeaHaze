import pytest

from scripts.s10_build_t_ledger import _append_verified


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
