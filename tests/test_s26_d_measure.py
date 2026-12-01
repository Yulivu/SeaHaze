from __future__ import annotations

from scripts.s26_d_measure import _save


def test_save_progress_round_trip(tmp_path):
    path = tmp_path / "progress.json"
    _save(path, {"rows": 2})
    assert path.read_text(encoding="utf-8") == '{"rows":2}'
    assert not path.with_suffix(".tmp").exists()
