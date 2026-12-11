#!/usr/bin/env python3
"""Verify generated updates, apply v2, and produce a gated pre-judge core.

This is not a judge or base-rate check and does not declare a final dataset.
Interrupted output files are retained and a resumed run uses a new filename.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from pathlib import Path

from scripts.reset_p7_core_build import file_digest, validate_candidate_pool
from scripts.reset_p7_core_helpers import check_core_design, select_cell_quota
from scripts.reset_p7_generate_updates import completed_updates, validate_candidate_summary
from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.core_p7_ids import read_id_manifest, verify_f2_split
from seahaze.reset.core_p7_updates import collect_requests, resolve_items
from seahaze.reset.history_p7 import rewrite_p7_history


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_generated(items_path, items, update_dir):
    manifest = json.loads((update_dir / "manifest_private.json").read_text(encoding="utf-8"))
    summary = json.loads((update_dir / "summary_private.json").read_text(encoding="utf-8"))
    requests = collect_requests(items)
    if (manifest.get("items_digest_private") != file_digest(items_path)
            or manifest.get("items") != len(items) or manifest.get("updates") != len(requests)
            or manifest.get("max_new_tokens") != 64 or manifest.get("thinking") is not False
            or manifest.get("temperature") != 0 or manifest.get("backend") != "vllm"
            or manifest.get("batch_items") != 1):
        raise ValueError("update run manifest or generation protocol mismatch")
    results = completed_updates(update_dir / "updates_private", sorted(requests))
    resolved, recomputed = resolve_items(items, requests, results)
    name = summary.get("output_file")
    if (not isinstance(name, str) or not re.fullmatch(r"generated_private\.\d{4}\.jsonl", name)
            or any(summary.get(key) != value for key, value in recomputed.items())
            or read_rows(update_dir / name) != resolved):
        raise ValueError("generated output or summary does not match validated update checkpoints")
    calls = [attempt for result in results.values() for attempt in result["attempts_private"]]
    return resolved, recomputed, calls


def finalize_core(resolved, *, dev_ids, reserved_ids, calls, generation_required, per_cell, seed):
    rewritten = [rewrite_p7_history(item) for item in resolved]
    dev = [{"base_id": base} for base in dev_ids]
    gate = check_core_design(rewritten, dev, sealed_base_ids=reserved_ids, generation_calls=calls,
                             generation_required=generation_required, per_cell=per_cell)
    if not gate["pass"]:
        return [], gate
    selected, shortfalls = select_cell_quota(rewritten, per_cell=per_cell, seed=seed)
    if shortfalls:
        raise ValueError("quota selection disagrees with the candidate gate")
    selected_gate = check_core_design(selected, dev, sealed_base_ids=reserved_ids, generation_calls=calls,
                                      generation_required=generation_required, per_cell=per_cell)
    if not selected_gate["pass"]:
        raise ValueError("selected core failed the design gate")
    return selected, selected_gate


def run(args):
    if args.per_cell < 250:
        raise ValueError("formal P7 construction requires at least 250 per cell")
    paths = [args.sealed_ids, args.reserved_ids, args.dev_ids]
    if len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) != 3:
        raise ValueError("independent identifier manifests must be distinct files")
    sealed, reserved_list, dev_list = [read_id_manifest(path) for path in paths]
    active, reserved = verify_f2_split(sealed, reserved_list, dev_list, seed=args.f2_seed)
    items = read_rows(args.items)
    validate_candidate_summary(args.items, args.candidate_summary, len(items))
    candidate_gate = validate_candidate_pool(items, active, reserved, set(dev_list), per_cell=args.per_cell)
    if not candidate_gate["pass"]:
        raise ValueError("candidate pool fails the independent pre-generation gate")
    resolved, update_summary, calls = verify_generated(args.items, items, args.update_dir)
    manifest = {"run_id": args.run_id, "code_commit": args.code_commit, "seed": args.seed,
                "f2_seed": args.f2_seed, "per_cell": args.per_cell,
                "input_digests_private": [file_digest(path) for path in
                                          [args.items, args.candidate_summary, *paths,
                                           args.update_dir / "manifest_private.json",
                                           args.update_dir / "summary_private.json"]]}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 core finalizer already running") from None
        manifest_path = args.out / "manifest_private.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("P7 finalizer manifest mismatch")
        else:
            _private_create(manifest_path, manifest)
        if (args.out / "summary_private.json").exists():
            raise ValueError("P7 finalization already completed; do not overwrite")
        selected, gate = finalize_core(resolved, dev_ids=dev_list, reserved_ids=reserved, calls=calls,
                                       generation_required=update_summary["required_updates"] > 0,
                                       per_cell=args.per_cell, seed=args.seed)
        summary = {"stage": "p7_prejudge_core", "pass": gate["pass"], "design_gate": gate,
                   "updates": update_summary, "selected_items": len(selected),
                   "judge_and_base_rate_pending": True}
        if gate["pass"]:
            for attempt in range(10_000):
                output = args.out / f"prejudge_core_private.{attempt:04d}.jsonl"
                try:
                    with output.open("x", encoding="utf-8") as handle:
                        os.chmod(output, 0o600)
                        for row in selected:
                            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    break
                except FileExistsError:
                    continue
            else:
                raise RuntimeError("P7 core output attempts exhausted")
            summary.update({"output_file": output.name, "output_digest_private": file_digest(output)})
        _private_create(args.out / "summary_private.json", summary)
        print(json.dumps({"phase": "p7_prejudge", "pass": gate["pass"], "errors": gate["errors"],
                          "selected_items": len(selected), "judge_and_base_rate_pending": True}), flush=True)
        return 0 if gate["pass"] else 1


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "candidate-summary", "update-dir", "sealed-ids", "reserved-ids", "dev-ids", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("run-id", "code-commit"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--f2-seed", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--per-cell", type=int, default=250)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
