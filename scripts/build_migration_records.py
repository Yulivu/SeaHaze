#!/usr/bin/env python3
"""Build migration manifests without reading model weights or patch tensors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

B3_RELATIVE = Path("runs/stage_b/b300-b3-rules-recompute-20261124-r1")
SMALL_HASH_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_tsv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _snapshot_records(manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = {key: manifest[key] for key in ("id", "repo_id", "revision")}
    files = []
    for row in manifest["files"]:
        if row["path"].startswith(".cache/"):
            continue
        files.append(
            {
                "path": row["path"],
                "bytes": int(row["bytes"]),
                "sha256": row["sha256"],
            }
        )
    return source, files


def _verified_small_hashes(model_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for name in SMALL_HASH_FILES:
        path = model_dir / name
        if path.is_file():
            rows.append({"file": name, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return rows


def _walk_files(root: Path) -> list[Path]:
    output = []
    for current, directories, filenames in os.walk(root):
        directories[:] = [
            name for name in directories if name not in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
        ]
        for name in filenames:
            output.append(Path(current) / name)
    return output


def _b3_patch_manifest(project_data: Path) -> list[dict[str, Any]]:
    run_dir = project_data / B3_RELATIVE
    summary = json.loads((run_dir / "stage_b_summary.json").read_text(encoding="utf-8"))
    metadata = summary["metadata"]
    rows = []
    for path in sorted((run_dir / "patch_cache").glob("*.pt")):
        stem = path.stem
        reference_set = next(
            value for value in ("demonstration", "default") if stem.endswith(f"-{value}")
        )
        base_id = stem[: -(len(reference_set) + 1)]
        rows.append(
            {
                "file_name": path.name,
                "bytes": path.stat().st_size,
                "base_question_id": base_id,
                "reference_set": reference_set,
                "model": metadata["model"],
                "model_revision": Path(metadata["model"]).name,
                "seed": metadata["seed"],
                "attention": metadata["attention"],
                "run_commit": metadata["commit"],
                "patchkv": json.dumps(metadata["patchkv"], sort_keys=True, separators=(",", ":")),
            }
        )
    if len(rows) != 72:
        raise ValueError(f"expected 72 B3 patch files, found {len(rows)}")
    return rows


def _other_pt_inventory(project_data: Path) -> list[dict[str, Any]]:
    excluded_root = project_data / B3_RELATIVE / "patch_cache"
    rows = []
    for path in _walk_files(project_data):
        if path.suffix != ".pt":
            continue
        if path.parent == excluded_root:
            continue
        if "full_vocab_rows" in path.parts:
            continue
        rows.append(
            {
                "path": str(path.relative_to(project_data)),
                "bytes": path.stat().st_size,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-data", type=Path, required=True)
    parser.add_argument("--model-8b", type=Path, required=True)
    parser.add_argument("--model-27b", type=Path, required=True)
    parser.add_argument("--pippa", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    source_rows = []
    for label, directory in (
        ("qwen3-8b", args.model_8b),
        ("qwen3.5-27b", args.model_27b),
        ("pippa", args.pippa),
    ):
        source, files = _snapshot_records(directory / "snapshot_manifest.json")
        source["label"] = label
        source["files"] = len(files)
        source["bytes"] = sum(row["bytes"] for row in files)
        source_rows.append(source)
        _write_tsv(
            args.out / f"{label}_files.tsv",
            files,
            ["path", "bytes", "sha256"],
        )

    b3_rows = _b3_patch_manifest(args.project_data)
    _write_tsv(
        args.out / "b3_patch_manifest.tsv",
        b3_rows,
        [
            "file_name",
            "bytes",
            "base_question_id",
            "reference_set",
            "model",
            "model_revision",
            "seed",
            "attention",
            "run_commit",
            "patchkv",
        ],
    )

    small_hashes = {
        label: _verified_small_hashes(directory)
        for label, directory in (
            ("qwen3-8b", args.model_8b),
            ("qwen3.5-27b", args.model_27b),
        )
    }
    other_pt = _other_pt_inventory(args.project_data)
    other_pt_bytes = sum(row["bytes"] for row in other_pt)
    report = {
        "sources": source_rows,
        "verified_small_file_hashes": small_hashes,
        "b3_patch_manifest": {
            "rows": len(b3_rows),
            "bytes": sum(row["bytes"] for row in b3_rows),
            "migrate_tensor_payload": False,
            "migrate_manifest": True,
        },
        "other_pt_inventory": {
            "rows": len(other_pt),
            "bytes": other_pt_bytes,
            "migrate_all": other_pt_bytes <= 5 * 1024**3,
            "items": other_pt,
        },
        "weight_shard_hashes": (
            "Taken from the frozen snapshot_manifest.json files; not recomputed "
            "while the GPU job is active."
        ),
    }
    _write_json(args.out / "source_and_tensor_manifest.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
