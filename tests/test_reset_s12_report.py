from scripts.reset_s12_report import _read_jsonl


def test_s12_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"item_id":"a"}\n\n{"item_id":"b"}\n', encoding="utf-8")

    assert [row["item_id"] for row in _read_jsonl(path)] == ["a", "b"]
