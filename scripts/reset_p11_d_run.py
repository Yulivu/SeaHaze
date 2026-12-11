#!/usr/bin/env python3
"""Prepare and checkpoint P11-D blind judges without relaxing coverage."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_p12_unique import native_generate
from scripts.reset_p13_relevance_run import completed
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.p11_d_audit import blind_jobs, expected_requirement, select
from seahaze.reset.p12_unique import native_prompt_ids
from seahaze.reset.p13_relevance import parse_vote


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    raw = args.records.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    selected, summary = select(records, per_cell=15, minimum=400, seed=20261211)
    if selected:
        require_resolved_histories([record["item"] for record in selected])
    for record in selected:
        if type(record.get("program_score_private")) is not bool:
            raise ValueError("P11-D raw program criterion is missing")
        record["expected_requirement_private"] = expected_requirement(record["item"])
    jobs = blind_jobs(selected)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "selected_private.json", {"items": selected})
    _private_create(args.out / "jobs_private.json", {"jobs": jobs})
    _private_create(args.out / "manifest_private.json", {
        "stage": "p11_d_prepared", "code_commit": args.code_commit,
        "records_digest_private": hashlib.sha256(raw).hexdigest(),
        "selected_digest_private": digest(args.out / "selected_private.json"),
        "jobs_digest_private": digest(args.out / "jobs_private.json"), "summary": summary,
        "unresolved_placeholders_checked": True,
    })
    print(json.dumps({"selected": len(selected), "shortfall_cells": len(summary["shortfalls"]),
                      "complete": summary["complete"]}))


def load(directory):
    manifest = json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
    if (manifest.get("stage") != "p11_d_prepared"
            or manifest.get("selected_digest_private") != digest(directory / "selected_private.json")
            or manifest.get("jobs_digest_private") != digest(directory / "jobs_private.json")):
        raise ValueError("P11-D preparation provenance mismatch")
    selected = json.loads((directory / "selected_private.json").read_text(encoding="utf-8"))["items"]
    jobs = json.loads((directory / "jobs_private.json").read_text(encoding="utf-8"))["jobs"]
    _, coverage = select(selected, per_cell=15, minimum=400, seed=20261211)
    if (jobs != blind_jobs(selected) or len(jobs) != manifest.get("summary", {}).get("selected")
            or coverage["complete"] != manifest.get("summary", {}).get("complete")
            or coverage["selected_by_cell"] != manifest.get("summary", {}).get("selected_by_cell")
            or any(record.get("expected_requirement_private") != expected_requirement(record["item"])
                   or type(record.get("program_score_private")) is not bool for record in selected)):
        raise ValueError("P11-D prepared jobs mismatch")
    return manifest, jobs


def judge(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P11-D local model execution not authorized")
    if args.physical_gpu not in {"0", "1"} or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("P11-D visible GPU mismatch")
    if (args.family not in {"qwen", "gemma"} or args.family not in str(args.model).lower()
            or args.model.name != args.model_revision or args.batch_items < 1 or args.max_model_len <= 64
            or not 0 < args.gpu_memory_utilization <= 0.8):
        raise ValueError("invalid P11-D judge configuration")
    manifest, jobs = load(args.out)
    if manifest.get("summary", {}).get("complete") is not True:
        raise ValueError("P11-D full audit coverage is incomplete")
    if manifest.get("unresolved_placeholders_checked") is not True:
        raise ValueError("P11-D source history placeholder check is missing")
    directory = args.out / args.family
    directory.mkdir(exist_ok=True, mode=0o700)
    rows_dir = directory / "rows_private"
    rows_dir.mkdir(exist_ok=True, mode=0o700)
    config = {"stage": "p11_d_judge", "family": args.family, "model_revision": args.model_revision,
              "jobs_digest_private": manifest["jobs_digest_private"], "code_commit": args.code_commit,
              "backend": "vllm", "thinking": False, "temperature": 0, "max_new_tokens": 64,
              "template_input": "native_token_ids", "physical_gpu": args.physical_gpu,
              "gpu_memory_utilization": args.gpu_memory_utilization, "max_model_len": args.max_model_len,
              "batch_items": args.batch_items}
    with (directory / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P11-D judge already running") from None
        path = directory / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError("P11-D judge configuration differs")
        else:
            _private_create(path, config)
        found = completed(rows_dir, jobs, args.family)
        pending = [index for index in range(len(jobs)) if index not in found]
        if not pending:
            print(json.dumps({"phase": "complete", "jobs": len(jobs)}))
            return
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        if any(len(native_prompt_ids(tokenizer, jobs[index]["messages"])) + 64 > args.max_model_len
               for index in pending):
            raise ValueError("P11-D judge context overflow")
        del tokenizer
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
            replies = native_generate(provider, [jobs[index] for index in indices])
            if len(replies) != len(indices):
                raise ValueError("P11-D judge generation incomplete")
            ensure_gpu_headroom(args.physical_gpu)
            for index, reply in zip(indices, replies, strict=True):
                if (not isinstance(reply.get("text"), str) or type(reply.get("output_tokens")) is not int
                        or not 0 <= reply["output_tokens"] <= 64):
                    raise ValueError("invalid P11-D judge response")
                row = {"job_id": jobs[index]["job_id"], "family": args.family,
                       "response_private": reply["text"], "output_tokens": reply["output_tokens"],
                       "vote": parse_vote(reply["text"])}
                for attempt in range(10_000):
                    try:
                        _private_create(rows_dir / f"{index:08d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("P11-D checkpoint attempts exhausted")
        if len(completed(rows_dir, jobs, args.family)) != len(jobs):
            raise ValueError("P11-D judge checkpoints incomplete")
        print(json.dumps({"phase": "complete", "jobs": len(jobs)}))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    for name in ("records", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--code-commit", required=True)
    run = sub.add_parser("judge")
    for name in ("model", "out"):
        run.add_argument(f"--{name}", type=Path, required=True)
    for name in ("family", "model-revision", "code-commit", "physical-gpu"):
        run.add_argument(f"--{name}", required=True)
    run.add_argument("--gpu-memory-utilization", type=float, required=True)
    run.add_argument("--max-model-len", type=int, default=4096)
    run.add_argument("--batch-items", type=int, default=1)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    return prepare(args) if args.phase == "prepare" else judge(args)


if __name__ == "__main__":
    main()
