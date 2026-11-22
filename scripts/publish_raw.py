#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from seahaze.data import manifest_for_tree
from seahaze.paths import ProjectPaths
from seahaze.text import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args()
    if not args.approve:
        print("Refusing to publish raw data without --approve", file=sys.stderr)
        return 2
    paths = ProjectPaths.from_env()
    source = args.source.resolve()
    target = paths.raw_data / args.dataset_id / args.revision
    if target.exists():
        raise SystemExit(f"Target already exists; refusing to overwrite: {target}")
    manifest_path = source / "snapshot_manifest.json"
    if not manifest_path.exists():
        raise SystemExit("Staging snapshot_manifest.json is missing")
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = manifest_for_tree(source)
    recorded_files = {
        row["path"]: row["sha256"] for row in recorded.get("files", []) if row.get("path") != "snapshot_manifest.json"
    }
    current_files = {row["path"]: row["sha256"] for row in current if row.get("path") != "snapshot_manifest.json"}
    if recorded_files != current_files:
        raise SystemExit("Staging manifest does not match current files")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)
    published = manifest_for_tree(target)
    published_hashes = {row["path"]: row["sha256"] for row in published}
    if any(published_hashes.get(path) != checksum for path, checksum in current_files.items()):
        raise SystemExit("Published checksum verification failed")
    write_json(
        target / "PUBLISHED_MANIFEST.json",
        {
            "dataset_id": args.dataset_id,
            "revision": args.revision,
            "source_manifest": str(manifest_path),
            "files": published,
        },
    )
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
