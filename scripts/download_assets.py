#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from seahaze.data import manifest_for_tree
from seahaze.paths import ProjectPaths
from seahaze.text import write_json

DATASETS = {
    "longmemeval-cleaned": {
        "repo_id": "xiaowu0162/longmemeval-cleaned",
        "repo_type": "dataset",
        "allow_patterns": [
            "README.md",
            ".gitattributes",
            "longmemeval_oracle.json",
            "longmemeval_s_cleaned.json",
        ],
    },
    "memoryagentbench": {
        "repo_id": "ai-hyz/MemoryAgentBench",
        "repo_type": "dataset",
        "allow_patterns": ["README.md", ".gitattributes", "data/Conflict_Resolution-*.parquet"],
    },
    "pippa": {
        "repo_id": "PygmalionAI/PIPPA",
        "repo_type": "dataset",
        "allow_patterns": ["README.md", ".gitattributes", "pippa_deduped.jsonl"],
    },
    "squad": {
        "repo_id": "rajpurkar/squad",
        "repo_type": "dataset",
        "allow_patterns": ["README.md", ".gitattributes", "plain_text/train-*.parquet"],
    },
}

MODELS = {
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-4b": "Qwen/Qwen3-4B",
}


def _revision(api: HfApi, repo_id: str, repo_type: str) -> str:
    if repo_type == "dataset":
        info = api.dataset_info(repo_id, files_metadata=True)
    else:
        info = api.model_info(repo_id, files_metadata=True)
    return info.sha


def download_dataset(name: str, output_root: Path) -> Path:
    spec = DATASETS[name]
    api = HfApi(endpoint=os.environ.get("HF_ENDPOINT"))
    revision = _revision(api, spec["repo_id"], spec["repo_type"])
    target = output_root / "data" / "staging" / name / revision
    snapshot_download(
        repo_id=spec["repo_id"],
        repo_type=spec["repo_type"],
        revision=revision,
        allow_patterns=spec["allow_patterns"],
        local_dir=target,
    )
    manifest = manifest_for_tree(target)
    write_json(
        target / "snapshot_manifest.json",
        {
            "id": name,
            "repo_id": spec["repo_id"],
            "revision": revision,
            "files": manifest,
        },
    )
    return target


def download_model(name: str, output_root: Path) -> Path:
    repo_id = MODELS[name]
    api = HfApi(endpoint=os.environ.get("HF_ENDPOINT"))
    revision = _revision(api, repo_id, "model")
    target = output_root / "models" / "staging" / name / revision
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=target,
        ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "*.gguf"],
    )
    manifest = manifest_for_tree(target)
    write_json(
        target / "snapshot_manifest.json",
        {
            "id": name,
            "repo_id": repo_id,
            "revision": revision,
            "files": manifest,
        },
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS), default=[])
    parser.add_argument("--model", action="append", choices=sorted(MODELS), default=[])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    paths = ProjectPaths.from_env()
    paths.ensure_runtime_dirs()
    datasets = sorted(DATASETS) if args.all else args.dataset
    models = sorted(MODELS) if args.all else args.model
    results = {
        "datasets": {name: str(download_dataset(name, paths.project_data)) for name in datasets},
        "models": {name: str(download_model(name, paths.project_data)) for name in models},
    }
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
