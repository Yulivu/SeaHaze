#!/usr/bin/env python3
"""Audit existing self-checks and run P12's conditional third-judge protocol."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_p12_unique import completed, digest, load_run, read_json, read_rows
from seahaze.reset.p12_conditional import split_ids
from seahaze.reset.p12_gate import require_three_passing_selfchecks
from seahaze.reset.p12_unique import build_jobs, native_generate, parse_answer

FIRST = ("qwen", "gemma")
THIRD = "llama"


def audit(args):
    manifest, jobs = load_run(args.source)
    if manifest["input_digests_private"] != {"dev": digest(args.dev_items), "core": digest(args.core_items)}:
        raise ValueError("P12 source datasets do not match preparation")
    datasets = {"dev": read_rows(args.dev_items), "core": read_rows(args.core_items)}
    rebuilt, mapping = build_jobs(datasets)
    saved_mapping = read_json(args.source / "item_mapping_private.json")["items"]
    expected_mapping = [{"dataset": key[0], "item_id": key[1], "job_id": value}
                        for key, value in sorted(mapping.items())]
    if rebuilt != jobs or saved_mapping != expected_mapping:
        raise ValueError("P12 prompt, candidate order, or ground-truth mapping mismatch")
    sample = set(manifest["selfcheck_ids_private"])
    result = {}
    for family in FIRST:
        fam = read_json(args.source / family / "manifest_private.json")
        if (fam.get("family") != family or fam.get("thinking") is not False or fam.get("temperature") != 0
                or fam.get("template_input") != "native_token_ids" or fam.get("max_new_tokens") != 64
                or fam.get("jobs_digest_private") != manifest["jobs_digest_private"]):
            raise ValueError("P12 self-check provenance mismatch")
        rows = completed(args.source / family / "rows_private", jobs, family)
        selected = [(jobs[i], row) for i, row in rows.items() if jobs[i]["item_id"] in sample]
        if len(selected) != 100:
            raise ValueError("P12 self-check coverage incomplete")
        result[family] = {"n": len(selected), "correct": sum(row["vote"] == job["target"] for job, row in selected),
                          "invalid": sum(row["vote"] is None for _, row in selected)}
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "manifest_private.json", {
        "stage": "p12_conditional", "code_commit": args.code_commit, "source": str(args.source),
        "source_manifest_digest_private": digest(args.source / "manifest_private.json"),
        "jobs_digest_private": manifest["jobs_digest_private"],
        "mapping_digest_private": manifest["mapping_digest_private"],
        "input_digests_private": manifest["input_digests_private"], "events": len(jobs), "selfcheck": result,
        "prompt_changed": False,
        "review": "Exact prompt, shuffled numbering and strict parsing verified; ambiguous updates are not repaired "
                  "by exposing history or target labels. Below-threshold self-checks remain reported.",
    })
    print(json.dumps({"phase": "selfcheck_reviewed", "events": len(jobs), "selfcheck": result}), flush=True)


def load(args):
    info = read_json(args.out / "manifest_private.json")
    if info.get("stage") != "p12_conditional" or info.get("code_commit") != args.code_commit:
        raise ValueError("P12 conditional manifest mismatch")
    source = Path(info["source"])
    if info["source_manifest_digest_private"] != digest(source / "manifest_private.json"):
        raise ValueError("P12 source manifest changed")
    manifest, jobs = load_run(source)
    if (manifest["jobs_digest_private"] != info["jobs_digest_private"]
            or manifest["mapping_digest_private"] != info["mapping_digest_private"] or len(jobs) != info["events"]):
        raise ValueError("P12 source preparation changed")
    return info, source, manifest, jobs


def family_votes(out, source, manifest, jobs, family):
    if family not in FIRST:
        raise ValueError("expected a first-stage judge")
    sample = set(manifest["selfcheck_ids_private"])
    prior = completed(source / family / "rows_private", jobs, family)
    prior = {index: row for index, row in prior.items() if jobs[index]["item_id"] in sample}
    current = completed(out / family / "rows_private", jobs, family)
    if set(prior) & set(current):
        raise ValueError("duplicate P12 self-check event")
    return {jobs[index]["item_id"]: row["vote"] for index, row in (prior | current).items()}


def judge(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P12 model execution not authorized")
    if args.physical_gpu != "0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("P12 conditional run requires GPU0")
    if args.family not in str(args.model).lower() or args.model.name != args.model_revision:
        raise ValueError("P12 judge model identity mismatch")
    if not 0 < args.gpu_memory_utilization <= 0.8 or args.batch_items < 1:
        raise ValueError("invalid P12 resource configuration")
    selfcheck_report = getattr(args, "selfcheck_report", None)
    if selfcheck_report is None:
        raise ValueError("P12 full run requires three passing self-checks")
    require_three_passing_selfchecks(read_json(selfcheck_report))
    info, source, source_manifest, jobs = load(args)
    family = args.family
    if family in FIRST:
        if read_json(source / family / "manifest_private.json")["model_revision"] != args.model_revision:
            raise ValueError("self-check and full judge model differ")
        wanted = {job["item_id"] for job in jobs}
    else:
        first = family_votes(args.out, source, source_manifest, jobs, FIRST[0])
        second = family_votes(args.out, source, source_manifest, jobs, FIRST[1])
        wanted = split_ids(jobs, first, second)
    directory = args.out / family
    directory.mkdir(exist_ok=True, mode=0o700)
    rows_dir = directory / "rows_private"
    rows_dir.mkdir(exist_ok=True, mode=0o700)
    config = {"family": family, "model_revision": args.model_revision, "code_commit": args.code_commit,
              "jobs_digest_private": info["jobs_digest_private"], "backend": "vllm", "thinking": False,
              "temperature": 0, "max_new_tokens": 64, "template_input": "native_token_ids",
              "gpu_memory_utilization": args.gpu_memory_utilization, "physical_gpu": args.physical_gpu,
              "max_model_len": args.max_model_len, "batch_items": args.batch_items, "wanted": len(wanted)}
    with (directory / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P12 judge is already running") from None
        path = directory / "manifest_private.json"
        if path.exists():
            if read_json(path) != config:
                raise ValueError("P12 judge configuration differs")
        else:
            _private_create(path, config)
        done = completed(rows_dir, jobs, family)
        if any(jobs[i]["item_id"] not in wanted for i in done):
            raise ValueError("P12 checkpoint outside selected judge subset")
        if family in FIRST:
            existing = family_votes(args.out, source, source_manifest, jobs, family)
        else:
            existing = {jobs[i]["item_id"]: row["vote"] for i, row in done.items()}
        pending = [i for i, job in enumerate(jobs) if job["item_id"] in wanted and job["item_id"] not in existing]
        if not pending:
            print(json.dumps({"family": family, "phase": "complete", "events": len(wanted)}), flush=True)
            return
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch_items,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        for start in range(0, len(pending), args.batch_items):
            ensure_gpu_headroom(args.physical_gpu)
            indices = pending[start:start + args.batch_items]
            requests = [{"item_id": jobs[i]["item_id"], "messages": jobs[i]["messages"]} for i in indices]
            responses = native_generate(provider, requests)
            if len(responses) != len(indices):
                raise ValueError("P12 incomplete generation batch")
            ensure_gpu_headroom(args.physical_gpu)
            for index, response in zip(indices, responses, strict=True):
                if not isinstance(response["text"], str) or not 0 <= response["output_tokens"] <= 64:
                    raise ValueError("P12 invalid model output")
                row = {"item_id": jobs[index]["item_id"], "family": family, "response_private": response["text"],
                       "output_tokens": response["output_tokens"],
                       "vote": parse_answer(response["text"], jobs[index]["r_count"])}
                for attempt in range(10_000):
                    try:
                        _private_create(rows_dir / f"{index:06d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("P12 checkpoint attempts exhausted")
            print(json.dumps({"family": family, "phase": "judge", "completed_new": min(start + len(indices),
                              len(pending)), "pending_at_start": len(pending), "events": len(wanted)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    review = sub.add_parser("audit")
    for name in ("source", "dev-items", "core-items", "out"):
        review.add_argument(f"--{name}", type=Path, required=True)
    review.add_argument("--code-commit", required=True)
    run = sub.add_parser("judge")
    for name in ("out", "model"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--selfcheck-report", type=Path, required=True)
    for name in ("code-commit", "model-revision"):
        run.add_argument(f"--{name}", required=True)
    run.add_argument("--family", choices=(*FIRST, THIRD), required=True)
    run.add_argument("--physical-gpu", choices=("0",), required=True)
    run.add_argument("--max-model-len", type=int, default=4096)
    run.add_argument("--batch-items", type=int, default=16)
    run.add_argument("--gpu-memory-utilization", type=float, required=True)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    return audit(args) if args.command == "audit" else judge(args)


if __name__ == "__main__":
    main()
