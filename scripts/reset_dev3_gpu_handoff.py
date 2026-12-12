#!/usr/bin/env python3
"""Resume a dev3 given-position shard on another identical GPU without rewriting it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from scripts import reset_dev3_given_backend as given
from scripts import reset_p13_changed_main as changed
from scripts.reset_fresh_generate_stage import MemoryGuard, private_write
from scripts.reset_p7_eight_main import memory_fraction
from scripts.reset_p11_a_dev import ensure_gpu_headroom
from seahaze.reset.input_guard import require_resolved_histories


def validate_manifests(selection, manifest, raw, *, commit, model_revision, source_gpu):
    digest = hashlib.sha256(raw).hexdigest()
    if (selection.get("eligible_digest_private") != digest
            or selection.get("code_commit") != commit
            or selection.get("conditions") != list(given.CONDITIONS)):
        raise ValueError("selection provenance mismatch")
    expected = {
        "stage": "p13_section1_changed_generation", "run_id": "dev3-given-eight",
        "code_commit": commit, "backend": "huggingface", "items_digest_private": digest,
        "items": selection["changed_eligible"], "conditions": list(given.CONDITIONS),
        "seed": 20261212, "max_new_tokens": changed.MAX_NEW, "model_revision": model_revision,
        "physical_gpu": source_gpu, "thinking": False, "temperature": 0, "batch_items": 1,
        "relevance_judges_complete": False, "wrong_position_control_complete": False,
        "g1_evaluated": False,
    }
    if manifest != expected:
        raise ValueError("existing run provenance mismatch")


def run(args):
    if (args.source_gpu == args.gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)
            or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"):
        raise RuntimeError("handoff requires a distinct GPU and authorized session")
    import fcntl

    from transformers import AutoTokenizer

    from scripts import s17_target_interventions

    raw = (args.given / "eligible_items_private.jsonl").read_bytes()
    selection = json.loads((args.given / "selection_manifest_private.json").read_bytes())
    manifest = json.loads((args.given / "run" / "manifest_private.json").read_bytes())
    validate_manifests(selection, manifest, raw, commit=args.code_commit,
                       model_revision=args.model.name, source_gpu=args.source_gpu)
    changed.CONDITIONS = given.CONDITIONS
    items = changed.changed_items([json.loads(line) for line in raw.splitlines() if line.strip()],
                                  expected_total=selection["changed_eligible"],
                                  expected_changed=selection["changed_eligible"])
    require_resolved_histories(items)
    random.Random(manifest["seed"]).shuffle(items)
    run_dir = args.given / "run"
    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    try:
        with (run_dir / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rows = changed.checkpoints(run_dir / "rows_private", items, manifest["run_id"], args.code_commit)
            private_write(args.evidence, {"stage": "gpu_handoff", "source_gpu": args.source_gpu,
                          "execution_gpu": args.gpu, "code_commit": args.code_commit,
                          "handoff_code_commit": args.handoff_commit,
                          "existing_checkpoint_keys": [list(key) for key in sorted(rows)],
                          "original_manifest_preserved": True})
            tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
            changed.preflight(items, tokenizer, s17_target_interventions._prepare_messages)
            del tokenizer
            import torch

            def check_gpu():
                ensure_gpu_headroom(args.gpu)

            check_gpu()
            torch.cuda.set_per_process_memory_fraction(memory_fraction(args.gpu), 0)
            backend = given.GivenBackend(args.model, calibration_dir=args.given)
            try:
                check_gpu()
                changed.smoke(backend, check_gpu)
                print(json.dumps({"phase": "gpu_handoff_smoke_passed", "gpu": args.gpu}), flush=True)
                changed.evaluate(items, backend, run_dir / "rows_private", run_id=manifest["run_id"],
                                 commit=args.code_commit, check_gpu=check_gpu)
            finally:
                backend.close()
    finally:
        guard.stop.set()


def main():
    parser = argparse.ArgumentParser()
    for name in ("given", "model", "evidence"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("gpu", "source-gpu"):
        parser.add_argument(f"--{name}", choices=("0", "1"), required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--handoff-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
