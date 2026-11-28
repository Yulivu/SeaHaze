from __future__ import annotations

import json

from scripts import build_migration_records as records


def test_snapshot_records_excludes_huggingface_cache(tmp_path):
    manifest = {
        "id": "x",
        "repo_id": "owner/x",
        "revision": "abc",
        "files": [
            {"path": ".cache/huggingface/x", "bytes": 1, "sha256": "a"},
            {"path": "config.json", "bytes": 2, "sha256": "b"},
        ],
    }
    path = tmp_path / "snapshot_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    source, files = records._snapshot_records(path)

    assert source["repo_id"] == "owner/x"
    assert files == [{"path": "config.json", "bytes": 2, "sha256": "b"}]
