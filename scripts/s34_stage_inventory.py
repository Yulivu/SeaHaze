#!/usr/bin/env python3
"""Stage Supplement 34 recovery artifacts and build a size inventory."""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
from pathlib import Path

EXCLUDED_SUFFIXES = {
    ".bundle",
    ".cache",
    ".env",
    ".lock",
    ".npz",
    ".npy",
    ".pt",
    ".pth",
    ".safetensors",
    ".tmp",
}
EXCLUDED_NAMES = {
    "s16_section4_raw.jsonl",
    "s18_c_localization_private_raw.jsonl",
}
LEGACY_DIRS = (
    "runs/s16",
    "runs/s17",
    "runs/s18",
    "runs/s19",
    "runs/s20",
    "runs/s20_addendum",
    "logs",
    "artifacts",
    "data/processed",
)


def _excluded(path: Path) -> bool:
    return (
        path.suffix.lower() in EXCLUDED_SUFFIXES
        or path.name in EXCLUDED_NAMES
        or "__pycache__" in path.parts
        or path.name.startswith(".env")
    )


def _category(relative: str) -> str:
    if relative.startswith("current-runs/s21/") or relative.startswith("current-runs/s22/") and "35" in relative:
        return "B"
    if "/public/" in f"/{relative}" or relative.startswith("current-runs/s26/smoke-cicm/"):
        return "B"
    if relative.startswith("legacy/runs/s16/") or relative.startswith("legacy/runs/s17/"):
        return "B"
    if relative.startswith("legacy/runs/s18/") or relative.startswith("legacy/runs/s19/"):
        return "B"
    if relative.startswith("legacy/logs/") or relative.startswith("legacy/artifacts/"):
        return "B"
    return "A"


def _duplicate_worker(path: Path) -> bool:
    if not path.name.startswith("worker-") or path.suffix != ".jsonl":
        return False
    merged = path.parent / "responses_merged_private.jsonl"
    return merged.exists() and filecmp.cmp(path, merged, shallow=False)


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if target.exists():
        return
    if source.is_symlink():
        shutil.copy2(source.resolve(strict=True), target)
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _iter_current(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] == "s34":
            continue
        yield path, Path("current-runs") / relative


def _iter_legacy(root: Path):
    for relative_dir in LEGACY_DIRS:
        base = root / relative_dir
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file():
                yield path, Path("legacy") / path.relative_to(root)


def run(args) -> int:
    args.stage.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = []
    skipped = []
    for source, relative in [*_iter_current(args.current_runs), *_iter_legacy(args.legacy_root)]:
        if _excluded(source):
            skipped.append(("excluded-pattern", source, relative))
            continue
        if _duplicate_worker(source):
            skipped.append(("duplicate-worker", source, relative))
            continue
        target = args.stage / relative
        _link(source, target)
        rows.append((_category(str(relative)), str(relative), source.stat().st_size))

    inventory = args.stage / "inventory.tsv"
    with inventory.open("w", encoding="utf-8") as handle:
        for category, relative, size in sorted(rows):
            handle.write(f"{category}\t{relative}\t{size}\n")
    skipped_path = args.stage / "excluded-source.tsv"
    with skipped_path.open("w", encoding="utf-8") as handle:
        for reason, source, relative in sorted(skipped, key=lambda row: str(row[2])):
            handle.write(f"{reason}\t{relative}\t{source.stat().st_size}\n")

    summary = {}
    for category, _relative, size in rows:
        counts = summary.setdefault(category, {"files": 0, "bytes": 0})
        counts["files"] += 1
        counts["bytes"] += size
    for category in ("A", "B"):
        counts = summary.get(category, {"files": 0, "bytes": 0})
        print(f"{category}\t{counts['files']}\t{counts['bytes']}")
    print(f"SKIPPED\t{len(skipped)}\t{sum(source.stat().st_size for _, source, _ in skipped)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--current-runs", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
