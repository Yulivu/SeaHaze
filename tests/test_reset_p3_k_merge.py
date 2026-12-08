from scripts.reset_p3_k_merge import _read_jsonl


def test_k_merge_jsonl_reader_skips_blanks(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a":1}\n\n{"a":2}\n', encoding="utf-8")

    assert len(_read_jsonl(path)) == 2
