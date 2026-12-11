import json

import pytest

from scripts.reset_dev3_retry_journal import append, latest


def test_interrupted_snapshot_is_retained_and_skipped(tmp_path):
    root = tmp_path / "journal"
    path = append(root, {"step": 1})
    (root / "000001.json").write_text('{"step":')
    assert latest(root) == {"step": 1}
    newer = append(root, {"step": 2})
    assert newer.name == "000002.json"
    assert latest(root) == {"step": 2}
    assert json.loads(path.read_text()) == {"step": 1}
    assert (root / "000001.json").exists()


def test_unexpected_filename_is_rejected(tmp_path):
    append(tmp_path, {"step": 1})
    (tmp_path / "zz.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected"):
        latest(tmp_path)
