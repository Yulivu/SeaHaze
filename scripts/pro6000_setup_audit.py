#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from seahaze.paths import ProjectPaths
from seahaze.provenance import git_state

DATASETS = {
    "longmemeval-cleaned": "98d7416c24c778c2fee6e6f3006e7a073259d48f",
    "memoryagentbench": "7ea066982b140a19337e17e60d45d4076e042faf",
    "pippa": "6412b0cae4d879b678e7a33df3ba076b9581f4d4",
    "squad": "7b6d24c440a36b6815f21b70d25016731768db1f",
}

MODELS = {
    "qwen3-8b": "b968826d9c46dd6066d109eabc6255188de91218",
    "qwen3-4b": "1cfa9a7208912126459214e8b04321603b3df60c",
}


def gpu_state() -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader",
    ]
    output = subprocess.check_output(command, text=True).strip().splitlines()
    rows = []
    for line in output:
        index, uuid, used, total, utilization = [value.strip() for value in line.split(",")]
        rows.append(
            {
                "index": index,
                "uuid": uuid,
                "memory_used": used,
                "memory_total": total,
                "utilization": utilization,
            }
        )
    return rows


def artifact(path: Path) -> dict[str, object]:
    manifest_path = path / "PUBLISHED_MANIFEST.json"
    if not manifest_path.exists():
        manifest_path = path / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    return {
        "path": str(path),
        "manifest": str(manifest_path),
        "file_count": len(files),
        "bytes": sum(int(row["bytes"]) for row in files),
        "expected_file_count": len([item for item in path.rglob("*") if item.is_file()]) - 1,
    }


def main() -> int:
    paths = ProjectPaths.from_env()
    code_manifest_path = paths.code_root / "docs/project/LOCAL_CODE_MANIFEST.json"
    code_manifest = json.loads(code_manifest_path.read_text(encoding="utf-8"))
    patchkv_root = paths.project_data / "artifacts/third_party/PatchKV/fd9f49063b905aea22b2d6d3cc429795fd1bea5b"
    report = {
        "project": "ACL_SeaHaze",
        "setup_completed": True,
        "experiments_started": False,
        "model_forward_runs": False,
        "code": {
            "path": str(paths.code_root),
            "tree_sha256": code_manifest["tree_sha256"],
            "file_count": len(code_manifest["files"]),
            "git": git_state(paths.code_root),
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": version("torch"),
            "transformers": version("transformers"),
            "datasets": version("datasets"),
            "accelerate": version("accelerate"),
        },
        "patchkv": {
            "path": str(patchkv_root),
            "commit": subprocess.check_output(
                ["git", "-C", str(patchkv_root), "rev-parse", "HEAD"],
                text=True,
            ).strip(),
        },
        "datasets": {name: artifact(paths.raw_data / name / revision) for name, revision in DATASETS.items()},
        "models": {name: artifact(paths.shared_weights / name / revision) for name, revision in MODELS.items()},
        "gpus": gpu_state(),
        "notes": [
            "No Stage A/B/C/D experiment was run.",
            "No model weights were loaded onto a GPU for this setup audit.",
            "The shared Pro6000 host was not shut down.",
        ],
    }
    output = paths.project_data / "artifacts/SETUP_REPORT.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
