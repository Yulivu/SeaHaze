import hashlib
import json

import pytest

from scripts.reset_core3_source_preflight import inspect


def setup_sources(tmp_path):
    source = tmp_path / "pippa_deduped.jsonl"
    records = [{"bot_name": "A", "conversation": [{"is_human": True, "message": "Hi."},
                {"is_human": False, "message": "Hello."}]} for _ in range(3)]
    source.write_text("".join(json.dumps(row) + "\n" for row in records))
    directory = tmp_path / "ids"
    directory.mkdir()
    manifest = {"provenance": {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                               "source_rows": 3}, "counts": {}, "split_digests": {}}
    for index, name in enumerate(("dev3", "demo", "core3")):
        path = directory / f"{name}.jsonl"
        path.write_text(json.dumps(f"pippa|{index:06d}") + "\n")
        manifest["counts"][name] = 1
        manifest["split_digests"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "READY.json").write_text(json.dumps(manifest))
    return source, directory


def test_preflight_uses_only_named_nonsealed_ids_and_returns_counts(tmp_path):
    source, directory = setup_sources(tmp_path)
    result = inspect(source, directory)
    assert result["splits"]["demo"] == {"ids": 1, "source_usable": 1, "source_rejected": 0,
                                         "alternating_both_roles": 1}
    assert "pippa|" not in str(result)
    assert not (directory / "sealed.jsonl").exists()


def test_preflight_rejects_changed_or_overlapping_split(tmp_path):
    source, directory = setup_sources(tmp_path)
    demo = directory / "demo.jsonl"
    demo.write_text((directory / "dev3.jsonl").read_text())
    with pytest.raises(ValueError, match="manifest"):
        inspect(source, directory)
    ready = json.loads((directory / "READY.json").read_bytes())
    ready["split_digests"]["demo"] = hashlib.sha256(demo.read_bytes()).hexdigest()
    (directory / "READY.json").write_text(json.dumps(ready))
    with pytest.raises(ValueError, match="overlap"):
        inspect(source, directory)
