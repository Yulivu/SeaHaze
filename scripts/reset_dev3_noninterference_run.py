"""Run the 65-item noninterference experiment on one authorized local GPU."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
from pathlib import Path

from scripts import reset_dev3_behavior_worker as worker
from scripts.reset_dev3_versions import historical_partition, validate_noninterference, validate_reissued
from scripts.reset_list_judge_selfcheck import file_hash, model_files
from seahaze.reset.private_checkpoints import Checkpoints

ROOT = Path(__file__).resolve().parents[1]


def load_release(original_path, manifest_path, release_path):
    original, failed = historical_partition(original_path.read_bytes(), json.loads(manifest_path.read_bytes()))
    release = json.loads(release_path.read_bytes())
    if release.get("version") != "dev3-reissued-v1":
        raise ValueError("published dev3-reissued-v1 input required")
    mapping = release["mapping"]
    if (len(mapping) != 44 or {row["item_id"] for row in mapping} != failed
            or any(row["verdict"]["accepted"] is not True for row in mapping)):
        raise ValueError("reissued acceptance mapping incomplete")
    validate_reissued(original, release["items"], failed)
    return original, failed, release["items"]


def load_inputs(original_path, manifest_path, release_path, reference_path):
    original, failed, items = load_release(original_path, manifest_path, release_path)
    reference = json.loads(reference_path.read_bytes())
    return validate_noninterference(original, items, reference, failed)["items"]


def identity(items, family, model, revision, gpu, input_paths, *, immutable_cache=None):
    if family not in {"qwen", "mistral"} or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("model family and full revision required")
    scripts = sorted((ROOT / "scripts").glob("reset_*.py")) + sorted((ROOT / "scripts").glob("s*.py"))
    sources = scripts + sorted((ROOT / "src/seahaze/reset").glob("*.py"))
    return {"stage": "dev3_noninterference", "input_sha256": worker.input_digest(items, "noninterference"),
            "files": {name: file_hash(path) for name, path in input_paths.items()},
            "source_files": {str(path.relative_to(ROOT)): file_hash(path) for path in sources},
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "model_family": family, "revision_claimed": revision,
            "model_files": model_files(model, immutable_cache=immutable_cache), "gpu": gpu,
            "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "tokenizers")},
            "conditions": list(worker.GIVEN), "decode": "greedy_full_256"}


def execute(args, items):
    if (os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)):
        raise RuntimeError("execute requires an authorized isolated GPU session and offline model loading")
    os.umask(0o077)
    paths = {name: getattr(args, name) for name in ("original", "manifest", "release", "reference")}
    provenance = identity(items, args.family, args.model, args.revision, args.gpu, paths,
                          immutable_cache=getattr(args, "immutable_model_cache", None))
    with Checkpoints(args.run, provenance, worker.keys(items, "noninterference")) as store:
        if len(store.load()) == len(store.keys):
            return worker.run(items, "noninterference", store, lambda: None)
        import pynvml
        import torch

        from scripts.reset_active_rejudge import ExternalUseGuard
        from scripts.reset_fresh_generate_stage import MemoryGuard
        from scripts.reset_noninterference_backend import NoninterferenceBackend
        from scripts.reset_p7_eight_main import memory_fraction
        from scripts.reset_p11_a_dev import ensure_gpu_headroom

        guard, sharing = MemoryGuard(args.gpu), ExternalUseGuard(args.gpu, pynvml)
        if not sharing.safe():
            raise RuntimeError("another process is using this GPU")
        torch.cuda.set_per_process_memory_fraction(memory_fraction(args.gpu), 0)
        guard.thread.start()
        sharing.thread.start()
        try:
            return worker.run(items, "noninterference", store,
                              lambda: NoninterferenceBackend(args.model, model_family=args.family),
                              check=lambda: ensure_gpu_headroom(args.gpu))
        finally:
            guard.stop.set()
            sharing.done.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "manifest", "release", "reference", "model", "run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--family", choices=("qwen", "mistral"), required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--immutable-model-cache", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", args.gpu) or not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("invalid GPU or revision")
    missing = [name for name in ("original", "manifest", "release", "reference")
               if not getattr(args, name).is_file()]
    if missing:
        if args.execute:
            raise ValueError(f"missing input files: {', '.join(missing)}")
        print(json.dumps({"stage": "noninterference_plan", "missing": missing, "loads_model": False}))
        return
    items = load_inputs(args.original, args.manifest, args.release, args.reference)
    if not args.execute:
        print(json.dumps({"stage": "noninterference_plan", "items": len(items),
                          "conditions": len(items) * len(worker.GIVEN), "loads_model": False}))
        return
    print(json.dumps(execute(args, items), sort_keys=True))


if __name__ == "__main__":
    main()
