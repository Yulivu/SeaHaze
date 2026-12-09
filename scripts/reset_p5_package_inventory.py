#!/usr/bin/env python3
"""Report package size and the largest package files without checksumming."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _files(package_dir: Path) -> list[tuple[str, int]]:
    output = []
    for path in package_dir.rglob("*"):
        if path.is_file():
            output.append((path.relative_to(package_dir).as_posix(), path.stat().st_size))
    return sorted(output, key=lambda row: (-row[1], row[0]))


def _markdown(report: dict) -> str:
    lines = [
        "# P5 package inventory",
        "",
        f"- Archive bytes: {report['archive_bytes']}",
        f"- Uncompressed bytes: {report['uncompressed_bytes']}",
        f"- Files: {report['files']}",
        "",
        "## Largest 20 files",
        "",
        "| Rank | Bytes | Path |",
        "|---:|---:|---|",
    ]
    for rank, row in enumerate(report["largest"], start=1):
        lines.append(f"| {rank} | {row['bytes']} | {row['path']} |")
    lines += [
        "",
        "No checksum was calculated or reported.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    files = _files(args.package_dir)
    report = {
        "archive_bytes": args.archive.stat().st_size,
        "uncompressed_bytes": sum(size for _path, size in files),
        "files": len(files),
        "largest": [
            {"path": path, "bytes": size}
            for path, size in files[:20]
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "package_inventory.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "PACKAGE_INVENTORY.md").write_text(
        _markdown(report),
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in ("archive_bytes", "uncompressed_bytes", "files")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
