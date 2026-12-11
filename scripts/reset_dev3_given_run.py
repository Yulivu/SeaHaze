#!/usr/bin/env python3
"""Run the eight requested interventions on checked dev3 changed items."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts import reset_dev3_given_backend as given
from scripts import reset_p7_eight_main as p7
from scripts import reset_p13_changed_main as p13
from scripts.reset_fresh_generate_stage import MemoryGuard, private_write
from seahaze.reset.design import p7_design_valid
from seahaze.reset.revision_values import revision_value_status


def eligible_items(items, tokenizer, prepare):
    selected, rejected = [], Counter()
    for item in items:
        if item.get("operation") not in {"revoke", "revise"}:
            continue
        try:
            if not p7_design_valid(item) or revision_value_status(item) not in {"not_applicable", "different"}:
                raise ValueError("design")
            p13.preflight([item], tokenizer, prepare)
            p7.preflight_positions([item], tokenizer, prepare)
        except (ValueError, KeyError, TypeError):
            rejected["design_or_position_preflight"] += 1
        else:
            selected.append(item)
    return selected, dict(rejected)


def run(args):
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or os.getpid() != os.getpgrp()
            or os.getpid() != os.getsid(0) or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"):
        raise RuntimeError("given-position worker needs its own authorized GPU session")
    os.umask(0o077)
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    manifest_path = args.out / "selection_manifest_private.json"
    chosen_path = args.out / "eligible_items_private.jsonl"
    if args.out.exists():
        manifest = json.loads(manifest_path.read_bytes())
        selected_raw = chosen_path.read_bytes()
        selected = [json.loads(line) for line in selected_raw.splitlines() if line.strip()]
        if (manifest.get("input_digest_private") != hashlib.sha256(raw).hexdigest()
                or manifest.get("eligible_digest_private") != hashlib.sha256(selected_raw).hexdigest()
                or manifest.get("changed_eligible") != len(selected)
                or manifest.get("code_commit") != args.code_commit
                or manifest.get("conditions") != list(given.CONDITIONS)):
            raise ValueError("given-position resume provenance mismatch")
    else:
        from transformers import AutoTokenizer

        from scripts import s17_target_interventions

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        selected, rejected = eligible_items(items, tokenizer, s17_target_interventions._prepare_messages)
        del tokenizer
        if not selected:
            raise ValueError("no changed items passed position preflight")
        args.out.mkdir(mode=0o700)
        with chosen_path.open("x", encoding="utf-8") as handle:
            os.chmod(chosen_path, 0o600)
            for item in selected:
                handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        private_write(manifest_path, {
            "stage": "dev3_given_input", "input_digest_private": hashlib.sha256(raw).hexdigest(),
            "eligible_digest_private": hashlib.sha256(chosen_path.read_bytes()).hexdigest(),
            "input_items": len(items), "changed_eligible": len(selected), "rejected": rejected,
            "head_calibration": "three_fixed_synthetic_dialogues_not_dev_or_sealed",
            "code_commit": args.code_commit, "conditions": list(given.CONDITIONS),
        })
    p13.CONDITIONS = given.CONDITIONS
    p13.Backend = lambda model: given.GivenBackend(model, calibration_dir=args.out)
    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    try:
        return p13.run(SimpleNamespace(
            execute=True, physical_gpu=args.gpu, model=args.model, model_revision=args.model.name,
            items=chosen_path, out=args.out / "run", expected_total=len(selected), expected_changed=len(selected),
            seed=20261212, run_id="dev3-given-eight", code_commit=args.code_commit,
        ))
    finally:
        guard.stop.set()


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--code-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
