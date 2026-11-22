#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from seahaze.data import manifest_for_tree
from seahaze.paths import ProjectPaths
from seahaze.text import write_json

MIRROR_HOST = "hf-mirror.com"

DATASETS = {
    "longmemeval-cleaned": {
        "repo": "xiaowu0162/longmemeval-cleaned",
        "revision": "98d7416c24c778c2fee6e6f3006e7a073259d48f",
        "files": {
            "README.md": None,
            ".gitattributes": None,
            "longmemeval_oracle.json": 15_388_478,
            "longmemeval_s_cleaned.json": 277_383_467,
        },
    },
    "memoryagentbench": {
        "repo": "ai-hyz/MemoryAgentBench",
        "revision": "7ea066982b140a19337e17e60d45d4076e042faf",
        "files": {
            "README.md": None,
            ".gitattributes": None,
            "data/Conflict_Resolution-00000-of-00001.parquet": 1_491_588,
        },
    },
    "pippa": {
        "repo": "PygmalionAI/PIPPA",
        "revision": "6412b0cae4d879b678e7a33df3ba076b9581f4d4",
        "files": {
            "README.md": None,
            ".gitattributes": None,
            "pippa_deduped.jsonl": 256_837_235,
        },
    },
    "squad": {
        "repo": "rajpurkar/squad",
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "files": {
            "README.md": None,
            ".gitattributes": None,
            "plain_text/train-00000-of-00001.parquet": 14_458_314,
        },
    },
}

MODELS = {
    "qwen3-8b": {
        "repo": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "files": {
            "config.json": 728,
            "generation_config.json": 239,
            "merges.txt": 1_671_853,
            "model-00001-of-00005.safetensors": 3_996_250_744,
            "model-00002-of-00005.safetensors": 3_993_160_032,
            "model-00003-of-00005.safetensors": 3_959_604_768,
            "model-00004-of-00005.safetensors": 3_187_841_392,
            "model-00005-of-00005.safetensors": 1_244_659_840,
            "model.safetensors.index.json": 32_878,
            "tokenizer.json": 11_422_654,
            "tokenizer_config.json": 9_732,
            "vocab.json": 2_776_833,
        },
    },
    "qwen3-4b": {
        "repo": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "files": {
            "config.json": 726,
            "generation_config.json": 239,
            "merges.txt": 1_671_853,
            "model-00001-of-00003.safetensors": 3_957_900_840,
            "model-00002-of-00003.safetensors": 3_987_450_520,
            "model-00003-of-00003.safetensors": 99_630_640,
            "model.safetensors.index.json": 32_819,
            "tokenizer.json": 11_422_654,
            "tokenizer_config.json": 9_732,
            "vocab.json": 2_776_833,
        },
    },
}


def curl_file(
    *,
    url: str,
    output: Path,
    expected_bytes: int | None,
    interface: str,
    resolve_ip: str,
    xethub_ip: str,
    cdn_ip: str,
    cdn_lfs_ip: str,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if expected_bytes is not None and output.exists() and output.stat().st_size == expected_bytes:
        print(f"verified-existing {output} {expected_bytes}", flush=True)
        return
    resume = bool(expected_bytes is not None and expected_bytes > 1_000_000 and output.exists())
    if output.exists() and not resume:
        output.unlink()
    command = [
        "curl",
        "--noproxy",
        "*",
        "--interface",
        interface,
        "--resolve",
        f"{MIRROR_HOST}:443:{resolve_ip}",
        "--resolve",
        f"cas-bridge.xethub.hf.co:443:{xethub_ip}",
        "--resolve",
        f"cdn-lfs-us-1.hf.co:443:{cdn_ip}",
        "--resolve",
        f"cdn-lfs.hf.co:443:{cdn_lfs_ip}",
        "-L",
        "--fail",
        "--show-error",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "--output",
        str(output),
        url,
    ]
    if resume:
        command[command.index("--output") : command.index("--output")] = [
            "--continue-at",
            "-",
        ]
    print(f"download {url}", flush=True)
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError:
        if not resume:
            raise
        output.unlink(missing_ok=True)
        fallback = [part for part in command if part not in {"--continue-at", "-"}]
        subprocess.run(fallback, check=True)
    if expected_bytes is not None and output.stat().st_size != expected_bytes:
        raise RuntimeError(f"Size mismatch for {output}: {output.stat().st_size} != {expected_bytes}")


def download_dataset(
    name: str,
    output_root: Path,
    *,
    interface: str,
    resolve_ip: str,
    xethub_ip: str,
    cdn_ip: str,
    cdn_lfs_ip: str,
) -> Path:
    spec = DATASETS[name]
    target = output_root / "data" / "staging" / name / spec["revision"]
    for filename, expected in spec["files"].items():
        url = f"https://{MIRROR_HOST}/datasets/{spec['repo']}/resolve/{spec['revision']}/{filename}"
        curl_file(
            url=url,
            output=target / filename,
            expected_bytes=expected,
            interface=interface,
            resolve_ip=resolve_ip,
            xethub_ip=xethub_ip,
            cdn_ip=cdn_ip,
            cdn_lfs_ip=cdn_lfs_ip,
        )
    manifest = manifest_for_tree(target)
    write_json(
        target / "snapshot_manifest.json",
        {
            "id": name,
            "repo_id": spec["repo"],
            "revision": spec["revision"],
            "files": manifest,
        },
    )
    return target


def download_model(
    name: str,
    output_root: Path,
    *,
    interface: str,
    resolve_ip: str,
    xethub_ip: str,
    cdn_ip: str,
    cdn_lfs_ip: str,
) -> Path:
    spec = MODELS[name]
    target = output_root / "models" / "staging" / name / spec["revision"]
    for filename, expected in spec["files"].items():
        url = f"https://{MIRROR_HOST}/{spec['repo']}/resolve/{spec['revision']}/{filename}"
        curl_file(
            url=url,
            output=target / filename,
            expected_bytes=expected,
            interface=interface,
            resolve_ip=resolve_ip,
            xethub_ip=xethub_ip,
            cdn_ip=cdn_ip,
            cdn_lfs_ip=cdn_lfs_ip,
        )
    manifest = manifest_for_tree(target)
    write_json(
        target / "snapshot_manifest.json",
        {
            "id": name,
            "repo_id": spec["repo"],
            "revision": spec["revision"],
            "files": manifest,
        },
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS), default=[])
    parser.add_argument("--model", action="append", choices=sorted(MODELS), default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--interface", required=True)
    parser.add_argument("--resolve-ip", required=True)
    parser.add_argument("--xethub-ip", required=True)
    parser.add_argument("--cdn-ip", required=True)
    parser.add_argument("--cdn-lfs-ip", required=True)
    args = parser.parse_args()
    paths = ProjectPaths.from_env()
    paths.ensure_runtime_dirs()
    datasets = sorted(DATASETS) if args.all else args.dataset
    models = sorted(MODELS) if args.all else args.model
    result = {"datasets": {}, "models": {}}
    for name in datasets:
        result["datasets"][name] = str(
            download_dataset(
                name,
                paths.project_data,
                interface=args.interface,
                resolve_ip=args.resolve_ip,
                xethub_ip=args.xethub_ip,
                cdn_ip=args.cdn_ip,
                cdn_lfs_ip=args.cdn_lfs_ip,
            )
        )
    for name in models:
        result["models"][name] = str(
            download_model(
                name,
                paths.project_data,
                interface=args.interface,
                resolve_ip=args.resolve_ip,
                xethub_ip=args.xethub_ip,
                cdn_ip=args.cdn_ip,
                cdn_lfs_ip=args.cdn_lfs_ip,
            )
        )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
