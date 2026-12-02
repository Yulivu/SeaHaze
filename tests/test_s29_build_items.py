from __future__ import annotations

from scripts import s29_build_items


def test_load_filters_unretained_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"task_id":"a","retained":true}\n'
        '{"task_id":"b","retained":false}\n',
        encoding="utf-8",
    )

    rows = s29_build_items._load(path)

    assert set(rows) == {"a"}
