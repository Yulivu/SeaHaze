#!/usr/bin/env python3
"""Prepare and run the P12 local three-family uniqueness audit."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.p12_unique import FAMILIES, build_jobs, native_generate, parse_answer, selfcheck_ids


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    datasets = {"dev": read_rows(args.dev_items), "core": read_rows(args.core_items)}
    jobs, mapping = build_jobs(datasets)
    sample = selfcheck_ids(jobs)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "jobs_private.json", {"jobs": jobs})
    _private_create(args.out / "item_mapping_private.json", {
        "items": [{"dataset": key[0], "item_id": key[1], "job_id": value} for key, value in sorted(mapping.items())]})
    manifest = {"stage": "p12_prepare", "code_commit": args.code_commit, "events": len(jobs),
                "items": {key: len(value) for key, value in datasets.items()},
                "input_digests_private": {"dev": digest(args.dev_items), "core": digest(args.core_items)},
                "jobs_digest_private": digest(args.out / "jobs_private.json"),
                "mapping_digest_private": digest(args.out / "item_mapping_private.json"),
                "selfcheck_ids_private": sample, "seed": 20261211, "prompt_version": "p12_exact_v1"}
    _private_create(args.out / "manifest_private.json", manifest)
    print(json.dumps({"events": len(jobs), "items": manifest["items"], "selfcheck": len(sample)}), flush=True)
    return 0


def prepare_new_core(args):
    """Prepare P12 jobs for every resolved P7 candidate, never only selected probes."""
    from scripts.reset_p7_core_build import validate_p12_gate
    from scripts.reset_p7_core_finalize import verify_generated
    from scripts.reset_p7_generate_updates import validate_candidate_summary
    from scripts.reset_p7_judge_run import validate_prejudge
    from seahaze.reset.core_p7_checks import judge_jobs

    validate_p12_gate(args.p12_report)
    candidates = read_rows(args.items)
    validate_candidate_summary(args.items, args.candidate_summary, len(candidates))
    resolved, _, _ = verify_generated(args.items, candidates, args.update_dir)
    validate_prejudge(args.core_dir, resolved)
    jobs, mapping = build_jobs({"new_core": resolved})
    event_lookup = {}
    for item in resolved:
        job_id = mapping[("new_core", str(item["item_id"]))]
        if job_id is None:
            continue
        key = (str(item["history_id"]), str(item["setting"]["setting_id"]))
        if key in event_lookup and event_lookup[key] != job_id:
            raise ValueError("P12 core event mapping is inconsistent")
        event_lookup[key] = job_id
    original_jobs, _ = judge_jobs(resolved)
    if set(event_lookup) != {tuple(job["event_key_private"]) for job in original_jobs}:
        raise ValueError("P12 new-core events do not cover every P7 judge event")
    sample = selfcheck_ids(jobs)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "jobs_private.json", {"jobs": jobs})
    _private_create(args.out / "item_mapping_private.json", {
        "items": [{"dataset": key[0], "item_id": key[1], "job_id": value} for key, value in sorted(mapping.items())]})
    inputs = (args.items, args.candidate_summary, args.update_dir / "summary_private.json",
              args.core_dir / "summary_private.json", args.p12_report)
    manifest = {"stage": "p12_prepare", "scope": "p7_resolved_candidates", "code_commit": args.code_commit,
                "events": len(jobs), "items": {"new_core": len(resolved)},
                "input_digests_private": [digest(path) for path in inputs],
                "jobs_digest_private": digest(args.out / "jobs_private.json"),
                "mapping_digest_private": digest(args.out / "item_mapping_private.json"),
                "selfcheck_ids_private": sample, "seed": 20261211, "prompt_version": "p12_exact_v1"}
    _private_create(args.out / "manifest_private.json", manifest)
    print(json.dumps({"events": len(jobs), "candidate_items": len(resolved), "selfcheck": len(sample)}), flush=True)
    return 0


def load_run(root):
    manifest = read_json(root / "manifest_private.json")
    if (manifest.get("stage") != "p12_prepare" or manifest.get("prompt_version") != "p12_exact_v1"
            or manifest.get("jobs_digest_private") != digest(root / "jobs_private.json")
            or manifest.get("mapping_digest_private") != digest(root / "item_mapping_private.json")):
        raise ValueError("P12 preparation provenance mismatch")
    jobs = read_json(root / "jobs_private.json")["jobs"]
    if len(jobs) != manifest["events"] or selfcheck_ids(jobs) != manifest["selfcheck_ids_private"]:
        raise ValueError("P12 job or self-check coverage mismatch")
    return manifest, jobs


def completed(directory, jobs, family):
    found = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected judge checkpoint name")
        index = int(match.group(1))
        if index >= len(jobs):
            raise ValueError("judge index outside jobs")
        try:
            row = read_json(path)
        except json.JSONDecodeError:
            continue
        if (row.get("item_id") != jobs[index]["item_id"] or row.get("family") != family
                or not isinstance(row.get("response_private"), str)
                or row.get("vote") != parse_answer(row["response_private"], jobs[index]["r_count"])
                or not isinstance(row.get("output_tokens"), int) or not 0 <= row["output_tokens"] <= 64):
            raise ValueError("judge checkpoint provenance mismatch")
        if index in found:
            raise ValueError("duplicate completed judgment")
        found[index] = row
    return found


def judge(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P12 local model execution not authorized")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("P12 visible GPU mismatch")
    if args.family not in str(args.model).lower() or args.model.name != args.model_revision:
        raise ValueError("P12 model family or revision mismatch")
    if not 0 < args.gpu_memory_utilization <= 0.8 or args.batch_items < 1:
        raise ValueError("P12 resource configuration invalid")
    manifest, jobs = load_run(args.out)
    if args.phase == "all":
        audit = read_json(args.out / "selfcheck_audit.json")
        if audit.get("complete") is not True or audit.get("reviewed") is not True:
            raise ValueError("self-check audit must be completed and reviewed")
    directory = args.out / args.family
    directory.mkdir(exist_ok=True, mode=0o700)
    rows_dir = directory / "rows_private"
    rows_dir.mkdir(exist_ok=True, mode=0o700)
    settings = {"family": args.family, "model_revision": args.model_revision,
                "jobs_digest_private": manifest["jobs_digest_private"], "code_commit": args.code_commit,
                "backend": "vllm", "thinking": False, "temperature": 0, "max_new_tokens": 64,
                "template_input": "native_token_ids",
                "gpu_memory_utilization": args.gpu_memory_utilization, "physical_gpu": args.physical_gpu,
                "max_model_len": args.max_model_len, "batch_items": args.batch_items}
    with (directory / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P12 family already running") from None
        path = directory / "manifest_private.json"
        if path.exists():
            if read_json(path) != settings:
                raise ValueError("P12 family manifest mismatch")
        else:
            _private_create(path, settings)
        done = completed(rows_dir, jobs, args.family)
        sample = set(manifest["selfcheck_ids_private"])
        pending = [i for i, job in enumerate(jobs) if i not in done and
                   (args.phase == "all" or job["item_id"] in sample)]
        if not pending:
            print(json.dumps({"family": args.family, "phase": args.phase, "remaining": 0}), flush=True)
            return 0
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
            for i, response in zip(indices, responses, strict=True):
                if not isinstance(response["text"], str) or not 0 <= response["output_tokens"] <= 64:
                    raise ValueError("P12 invalid generation result")
                row = {"item_id": jobs[i]["item_id"], "family": args.family,
                       "response_private": response["text"], "output_tokens": response["output_tokens"],
                       "vote": parse_answer(response["text"], jobs[i]["r_count"])}
                for attempt in range(10_000):
                    try:
                        _private_create(rows_dir / f"{i:06d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("P12 checkpoint attempts exhausted")
            print(json.dumps({"family": args.family, "phase": args.phase,
                              "completed_this_phase": min(start + len(indices), len(pending)),
                              "pending_at_start": len(pending)}), flush=True)
        return 0


def selfcheck(args):
    manifest, jobs = load_run(args.out)
    sample = set(manifest["selfcheck_ids_private"])
    result = {}
    for family in FAMILIES:
        rows = completed(args.out / family / "rows_private", jobs, family)
        selected = [(jobs[i], row) for i, row in rows.items() if jobs[i]["item_id"] in sample]
        if len(selected) != 100:
            raise ValueError("P12 self-check coverage incomplete")
        correct = sum(row["vote"] == job["target"] for job, row in selected)
        invalid = sum(row["vote"] is None for _, row in selected)
        result[family] = {"n": 100, "correct": correct, "invalid": invalid, "passes_95_percent": correct >= 95}
    print(json.dumps({"selfcheck": result}), flush=True)
    if args.reviewed:
        _private_create(args.out / "selfcheck_audit.json", {
            "complete": True, "reviewed": True, "selfcheck": result, "prompt_changed": False,
            "checks": ["exact_prompt", "number_mapping", "strict_number_parser"],
            "note": "Below-threshold judges continue unchanged after inspection; results remain reported."})
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in ("dev-items", "core-items", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--code-commit", required=True)
    new_core = sub.add_parser("prepare-new-core")
    for name in ("items", "candidate-summary", "update-dir", "core-dir", "p12-report", "out"):
        new_core.add_argument(f"--{name}", type=Path, required=True)
    new_core.add_argument("--code-commit", required=True)
    run = sub.add_parser("judge")
    for name in ("out", "model"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--family", choices=FAMILIES, required=True)
    run.add_argument("--phase", choices=("selfcheck", "all"), required=True)
    run.add_argument("--model-revision", required=True)
    run.add_argument("--code-commit", required=True)
    run.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.38)
    run.add_argument("--batch-items", type=int, default=16)
    run.add_argument("--max-model-len", type=int, default=4096)
    run.add_argument("--execute", action="store_true")
    check = sub.add_parser("selfcheck")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--reviewed", action="store_true")
    args = parser.parse_args()
    return {"prepare": prepare, "prepare-new-core": prepare_new_core,
            "judge": judge, "selfcheck": selfcheck}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
