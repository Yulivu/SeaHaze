import os

import pytest

from scripts import reset_list_judge_selfcheck as selfcheck


def test_cache_reuses_hashes_and_invalidates_changes(tmp_path, monkeypatch):
    model, cache = tmp_path / "model", tmp_path / "cache"
    model.mkdir()
    weights = model / "model.safetensors"
    weights.write_bytes(b"original")
    (model / "tokenizer.json").write_text("a")
    hashed = []
    original = selfcheck.file_hash

    def record(path):
        hashed.append(path)
        return original(path)

    monkeypatch.setattr(selfcheck, "file_hash", record)
    first = selfcheck.model_files(model, immutable_cache=cache)
    assert len(hashed) == 2
    assert selfcheck.model_files(model, immutable_cache=cache) == first
    assert len(hashed) == 2
    previous_mtime = weights.stat().st_mtime_ns
    weights.write_bytes(b"modified")
    os.utime(weights, ns=(previous_mtime, previous_mtime))
    second = selfcheck.model_files(model, immutable_cache=cache)
    assert second != first and len(hashed) == 4
    (model / "config.json").write_text("new")
    assert len(selfcheck.model_files(model, immutable_cache=cache)) == 3
    assert len(hashed) == 7


def test_cache_rejects_changes_during_hash_and_cache_inside_snapshot(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    weights = model / "model.safetensors"
    weights.write_bytes(b"original")
    with pytest.raises(ValueError, match="outside"):
        selfcheck.model_files(model, immutable_cache=model / "cache")
    original = selfcheck.file_hash

    def change(path):
        result = original(path)
        weights.write_bytes(b"changed")
        return result

    monkeypatch.setattr(selfcheck, "file_hash", change)
    with pytest.raises(ValueError, match="changed during hashing"):
        selfcheck.model_files(model, immutable_cache=tmp_path / "cache")


def test_cache_follows_and_invalidates_weight_symlinks(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"same")
    second.write_bytes(b"other")
    link = model / "model.safetensors"
    link.symlink_to(first)
    calls = []
    original = selfcheck.file_hash
    monkeypatch.setattr(selfcheck, "file_hash", lambda path: calls.append(path) or original(path))
    before = selfcheck.model_files(model, immutable_cache=tmp_path / "cache")
    assert selfcheck.model_files(model, immutable_cache=tmp_path / "cache") == before
    assert len(calls) == 1
    link.unlink()
    link.symlink_to(second)
    assert selfcheck.model_files(model, immutable_cache=tmp_path / "cache") != before
    assert len(calls) == 2
