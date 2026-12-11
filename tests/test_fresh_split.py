import json
import stat

import pytest

from seahaze.reset.fresh_split import SPLITS, split_ids, write_id_splits


def test_splits_are_deterministic_disjoint_and_complete():
    ids = [f"pippa|{n:06d}" for n in range(410)]
    parts = split_ids(ids, seed="fresh-test", dev3=60, demo=25)
    assert parts == split_ids(reversed(ids), seed="fresh-test", dev3=60, demo=25)
    assert parts != split_ids(ids, seed="another-test", dev3=60, demo=25)
    assert [len(parts[name]) for name in SPLITS] == [300, 60, 25, 25]
    assert set().union(*(set(parts[name]) for name in SPLITS)) == set(ids)
    assert sum(len(set(parts[name])) for name in SPLITS) == len(set(ids))


def test_fails_on_duplicates_and_insufficient_pool():
    with pytest.raises(ValueError, match="duplicate"):
        split_ids(["x"] * 500, seed="s", dev3=1, demo=1)
    with pytest.raises(ValueError, match="enough"):
        split_ids([str(i) for i in range(302)], seed="s", dev3=1, demo=1)


def test_write_is_private_exclusive_and_ready_last(tmp_path):
    parts = split_ids([str(i) for i in range(305)], seed="s", dev3=2, demo=1)
    path = tmp_path / "fresh"
    write_id_splits(path, parts, seed="s")
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert json.loads((path / "READY.json").read_text())["counts"]["sealed"] == 300
    for name in SPLITS:
        manifest = path / f"{name}.jsonl"
        assert stat.S_IMODE(manifest.stat().st_mode) == 0o600
        assert [json.loads(line) for line in manifest.read_text().splitlines()] == parts[name]
    with pytest.raises(FileExistsError):
        write_id_splits(path, parts, seed="s")


def test_invalid_split_never_creates_output(tmp_path):
    parts = split_ids([str(i) for i in range(305)], seed="s", dev3=2, demo=1)
    parts["core3"][0] = parts["dev3"][0]
    output = tmp_path / "bad"
    with pytest.raises(ValueError, match="overlapping"):
        write_id_splits(output, parts, seed="s")
    assert not output.exists()


def test_seed_mismatch_never_creates_output(tmp_path):
    parts = split_ids([str(i) for i in range(305)], seed="s", dev3=2, demo=1)
    output = tmp_path / "bad_seed"
    with pytest.raises(ValueError, match="recorded seed"):
        write_id_splits(output, parts, seed="different")
    assert not output.exists()
