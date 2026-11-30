#!/usr/bin/env python3
"""Download the pinned ACL_SeaHaze datasets and models on the Haiyi B300 host.

Revisions match the Pro6000 project contract so both hosts hold identical bytes.
Layout: /data/yuli/raw_data/<id>/<revision>/ and /data/yuli/models/<name>/<revision>/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download

from seahaze.data import manifest_for_tree
from seahaze.text import write_json

DATASETS = {
    "longmemeval-cleaned": {
        "repo_id": "xiaowu0162/longmemeval-cleaned",
        "revision": "98d7416c24c778c2fee6e6f3006e7a073259d48f",
        "allow_patterns": [
            "README.md",
            ".gitattributes",
            "longmemeval_oracle.json",
            "longmemeval_s_cleaned.json",
        ],
    },
    "memoryagentbench": {
        "repo_id": "ai-hyz/MemoryAgentBench",
        "revision": "7ea066982b140a19337e17e60d45d4076e042faf",
        "allow_patterns": ["README.md", ".gitattributes", "data/Conflict_Resolution-*.parquet"],
    },
    "pippa": {
        "repo_id": "PygmalionAI/PIPPA",
        "revision": "6412b0cae4d879b678e7a33df3ba076b9581f4d4",
        "allow_patterns": ["README.md", ".gitattributes", "pippa_deduped.jsonl"],
    },
    "squad": {
        "repo_id": "rajpurkar/squad",
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "allow_patterns": ["README.md", ".gitattributes", "plain_text/train-*.parquet"],
    },
}

MODELS = {
    "qwen3-8b": {
        "repo_id": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
    },
    "qwen3-4b": {
        "repo_id": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
    },
    "mistral-small-3.1-24b": {
        "repo_id": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "revision": "6422280d08bb8453a133c022ef110d6fdef41559",
        # consolidated.safetensors duplicates the sharded weights
        "ignore_patterns": ["consolidated.safetensors"],
    },
    "qwen3.5-27b": {
        "repo_id": "Qwen/Qwen3.5-27B",
        "revision": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
    },
    "qwen3.8-27b": {
        "repo_id": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    },
}
MODEL_IGNORE = ["*.h5", "*.msgpack", "*.onnx", "*.gguf"]


def _fetch(name: str, spec: dict, repo_type: str, root: Path, extra: dict) -> dict:
    target = root / name / spec["revision"]
    started = time.monotonic()
    snapshot_download(
        repo_id=spec["repo_id"],
        repo_type=repo_type,
        revision=spec["revision"],
        local_dir=target,
        **extra,
    )
    files = manifest_for_tree(target)
    write_json(
        target / "snapshot_manifest.json",
        {"id": name, "repo_id": spec["repo_id"], "revision": spec["revision"], "files": files},
    )
    return {
        "path": str(target),
        "files": len(files),
        "seconds": round(time.monotonic() - started, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("/data/yuli/raw_data"))
    parser.add_argument("--model-root", type=Path, default=Path("/data/yuli/models"))
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS), default=[])
    parser.add_argument("--model", action="append", choices=sorted(MODELS), default=[])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    datasets = sorted(DATASETS) if args.all else args.dataset
    models = sorted(MODELS) if args.all else args.model
    results: dict[str, dict] = {"datasets": {}, "models": {}}
    for name in datasets:
        results["datasets"][name] = _fetch(
            name,
            DATASETS[name],
            "dataset",
            args.raw_root,
            {"allow_patterns": DATASETS[name]["allow_patterns"]},
        )
        print(json.dumps({name: results["datasets"][name]}), flush=True)
    for name in models:
        results["models"][name] = _fetch(
            name,
            MODELS[name],
            "model",
            args.model_root,
            {"ignore_patterns": MODEL_IGNORE + MODELS[name].get("ignore_patterns", [])},
        )
        print(json.dumps({name: results["models"][name]}), flush=True)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
