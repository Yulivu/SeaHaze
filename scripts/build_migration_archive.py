#!/usr/bin/env python3
"""Build compressed, checksummed migration snapshots for ACL SeaHaze."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

B3_PATCH_DIR = Path("runs/stage_b/b300-b3-rules-recompute-20261124-r1/patch_cache")
PART4_DIR = Path("runs/s20_addendum/s20-addendum-20261128-r1/r-preference-light")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_excluded(relative: Path, *, part3_snapshot: bool) -> bool:
    if relative.parts and relative.parts[0] == "cache":
        return True
    if "channel_test" in relative.parts:
        return True
    if B3_PATCH_DIR in relative.parents and relative.suffix == ".pt":
        return True
    if "full_vocab_rows" in relative.parts and relative.suffix == ".pt":
        return True
    if part3_snapshot and PART4_DIR in relative.parents:
        return True
    return False


def _collect(root: Path, *, part3_snapshot: bool) -> list[Path]:
    rows = []
    for current, directories, filenames in os.walk(root):
        directories[:] = sorted(
            name
            for name in directories
            if name not in {"__pycache__", ".pytest_cache", ".ruff_cache"}
        )
        current_path = Path(current)
        for name in sorted(filenames):
            path = current_path / name
            relative = path.relative_to(root)
            if _is_excluded(relative, part3_snapshot=part3_snapshot):
                continue
            if path.is_file() and not path.is_symlink():
                rows.append(relative)
    return rows


def _write_file_manifest(root: Path, relative_files: list[Path], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for relative in relative_files:
            item = root / relative
            handle.write(f"{_sha256(item)}  {relative.as_posix()}\n")


def _tar_gz(root: Path, relative_files: list[Path], file_list: Path, output: Path) -> None:
    file_list.write_text(
        "".join(f"{path.as_posix()}\n" for path in relative_files),
        encoding="utf-8",
    )
    subprocess.run(
        [
            "tar",
            "--use-compress-program=xz -3 -T4",
            "-cf",
            str(output),
            "-C",
            str(root),
            "--files-from",
            str(file_list),
        ],
        check=True,
    )


def _code_files(root: Path) -> list[Path]:
    rows = []
    for current, directories, filenames in os.walk(root):
        directories[:] = sorted(
            name
            for name in directories
            if name not in {".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
        )
        current_path = Path(current)
        for name in sorted(filenames):
            path = current_path / name
            if path.is_file() and not path.is_symlink():
                rows.append(path.relative_to(root))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-data", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--part3-snapshot", action="store_true")
    args = parser.parse_args()

    snapshot = args.out / args.label
    snapshot.mkdir(parents=True, exist_ok=True)
    project_files = _collect(args.project_data, part3_snapshot=args.part3_snapshot)
    code_files = _code_files(args.code_root)

    project_manifest = snapshot / "project_files.sha256"
    code_manifest = snapshot / "code_files.sha256"
    _write_file_manifest(args.project_data, project_files, project_manifest)
    _write_file_manifest(args.code_root, code_files, code_manifest)

    project_archive = snapshot / "project-data.tar.xz"
    code_archive = snapshot / "code-tree.tar.xz"
    _tar_gz(
        args.project_data,
        project_files,
        snapshot / "project-files.list",
        project_archive,
    )
    _tar_gz(
        args.code_root,
        code_files,
        snapshot / "code-files.list",
        code_archive,
    )

    bundle = snapshot / "code.bundle"
    subprocess.run(
        ["git", "-C", str(args.code_root), "bundle", "create", str(bundle), "--all"],
        check=True,
    )
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=args.code_root,
        check=True,
    )
    shutil.copy2(args.code_root / "docs/runbooks/MIGRATION_HANDOFF_20261128.md", snapshot / "HANDOFF.md")

    archive_files = [
        project_archive,
        project_manifest,
        code_archive,
        code_manifest,
        bundle,
        snapshot / "HANDOFF.md",
    ]
    with (snapshot / "SHA256SUMS").open("w", encoding="utf-8") as handle:
        for path in archive_files:
            handle.write(f"{_sha256(path)}  {path.name}\n")

    accounting = {
        "label": args.label,
        "part3_snapshot": args.part3_snapshot,
        "project": {
            "files": len(project_files),
            "source_bytes": sum((args.project_data / path).stat().st_size for path in project_files),
            "archive_bytes": project_archive.stat().st_size,
        },
        "code": {
            "files": len(code_files),
            "source_bytes": sum((args.code_root / path).stat().st_size for path in code_files),
            "archive_bytes": code_archive.stat().st_size,
        },
        "bundle_bytes": bundle.stat().st_size,
        "excluded": [
            "models",
            "raw datasets",
            "virtual environments",
            "vLLM cache",
            "B3 patch_cache/*.pt",
            "S11 full_vocab_rows/*.pt",
            "channel_test",
            "Part 4 directory in part3 snapshot",
        ],
    }
    (snapshot / "ACCOUNTING.json").write_text(
        json.dumps(accounting, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(accounting, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
