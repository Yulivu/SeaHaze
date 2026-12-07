#!/usr/bin/env python3
"""CPU preflight after restoring the ReSet machine."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REQUIRED_TAGS = (
    "method-freeze-v1",
    "method-freeze-v2",
    "method-freeze-v3",
    "method-freeze-v4",
)


def _git_tags(root: Path) -> set[str]:
    output = subprocess.check_output(["git", "-C", str(root), "tag", "--list"], text=True)
    return {line.strip() for line in output.splitlines() if line.strip()}


def _manifest_check(package: Path) -> dict:
    with tarfile.open(package, "r:gz") as archive:
        members = archive.getmembers()
        names = {member.name for member in members}
        prefix = next((name.split("/", 1)[0] for name in names if "/" in name), None)
        if prefix is None:
            raise ValueError("package has no top-level directory")
        manifest_name = f"{prefix}/manifest.tsv"
        manifest_member = archive.extractfile(manifest_name)
        if manifest_member is None:
            raise ValueError("manifest.tsv is missing")
        manifest = {}
        for line in manifest_member.read().decode("utf-8").splitlines():
            relative, size = line.rsplit("\t", 1)
            manifest[relative] = int(size)
        actual = {
            member.name[len(prefix) + 1 :]: member.size
            for member in members
            if member.isfile() and member.name.startswith(prefix + "/") and member.name != manifest_name
        }
        missing = sorted(set(manifest) - set(actual))
        extra = sorted(set(actual) - set(manifest))
        wrong = sorted(key for key in set(actual) & set(manifest) if actual[key] != manifest[key])
        return {
            "manifest_entries": len(manifest),
            "actual_entries": len(actual),
            "missing": len(missing),
            "extra": len(extra),
            "wrong_sizes": len(wrong),
        }


def run(args) -> int:
    tags = _git_tags(args.root)
    missing_tags = sorted(set(REQUIRED_TAGS) - tags)
    report = {
        "python": sys.version.split()[0],
        "git_head": subprocess.check_output(
            ["git", "-C", str(args.root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "required_tags_present": not missing_tags,
        "missing_tags": missing_tags,
        "package": str(args.package) if args.package else None,
        "package_bytes": args.package.stat().st_size if args.package else None,
        "manifest": _manifest_check(args.package) if args.package else None,
    }
    print(json.dumps(report, indent=2))
    manifest_ok = report["manifest"] is None or not any(
        report["manifest"][key] for key in ("missing", "extra", "wrong_sizes")
    )
    return 0 if not missing_tags and manifest_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--package", type=Path)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
