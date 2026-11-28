from __future__ import annotations

from scripts import s20_probe


def test_probe_judge_resume_allows_missing_output_file(tmp_path):
    path = tmp_path / "not_created.jsonl"

    assert s20_probe._judge_rows(None, None, [], path) == {}
