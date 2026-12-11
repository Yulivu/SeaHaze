#!/usr/bin/env python3
"""Prepare and resume independent P13 relevance judgments for saved replies."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_p12_unique import native_generate
from scripts.reset_p13_backend import CONDITIONS, MAX_NEW
from scripts.reset_p13_changed_main import changed_items, checkpoints
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.p12_unique import native_prompt_ids
from seahaze.reset.p13_relevance import build_jobs, parse_vote


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args):
    raw = args.items.read_bytes()
    manifest_path = args.source_run / "manifest_private.json"
    info = read_json(manifest_path)
    if (info.get("stage") != "p13_section1_changed_generation" or info.get("backend") != "huggingface"
            or info.get("conditions") != list(CONDITIONS) or info.get("max_new_tokens") != MAX_NEW
            or info.get("thinking") is not False or info.get("temperature") != 0
            or info.get("items_digest_private") != hashlib.sha256(raw).hexdigest()
            or info.get("model_revision") != args.original_model.name):
        raise ValueError("P13 relevance source provenance mismatch")
    items = changed_items([json.loads(line) for line in raw.splitlines() if line.strip()],
                          expected_total=args.expected_total, expected_changed=args.expected_changed)
    require_resolved_histories(items)
    if info.get("items") != len(items) or type(info.get("seed")) is not int:
        raise ValueError("P13 relevance item coverage mismatch")
    random.Random(info["seed"]).shuffle(items)
    rows = checkpoints(args.source_run / "rows_private", items, info["run_id"], info["code_commit"])
    if len(rows) != len(items) * len(CONDITIONS):
        raise ValueError("P13 relevance source incomplete")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.original_model), local_files_only=True)
    jobs = build_jobs(items, rows, CONDITIONS, tokenizer)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "jobs_private.json", {"jobs": jobs})
    _private_create(args.out / "manifest_private.json", {
        "stage": "p13_relevance_prepared", "code_commit": args.code_commit,
        "source_manifest_digest_private": digest(manifest_path), "items_digest_private": digest(args.items),
        "jobs_digest_private": digest(args.out / "jobs_private.json"), "jobs": len(jobs),
        "items": len(items), "conditions": len(CONDITIONS), "views": 2,
        "unresolved_placeholders_checked": True,
    })
    print(json.dumps({"items": len(items), "jobs": len(jobs), "conditions": len(CONDITIONS), "views": 2}))


def load_jobs(directory):
    manifest = read_json(directory / "manifest_private.json")
    if (manifest.get("stage") != "p13_relevance_prepared"
            or manifest.get("jobs_digest_private") != digest(directory / "jobs_private.json")):
        raise ValueError("P13 relevance preparation mismatch")
    jobs = read_json(directory / "jobs_private.json")["jobs"]
    ids = [job.get("job_id") for job in jobs]
    if (len(jobs) != manifest.get("jobs") or len(set(ids)) != len(ids)
            or len(jobs) != manifest.get("items", 0) * manifest.get("conditions", 0) * 2
            or manifest.get("views") != 2):
        raise ValueError("P13 relevance prepared coverage mismatch")
    return manifest, jobs


def completed(directory, jobs, family):
    result = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{8})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected P13 relevance checkpoint filename")
        index = int(match.group(1))
        if index >= len(jobs):
            raise ValueError("P13 relevance checkpoint outside jobs")
        try:
            row = read_json(path)
        except json.JSONDecodeError:
            continue
        vote = row.get("vote")
        if (row.get("job_id") != jobs[index]["job_id"] or row.get("family") != family
                or not isinstance(row.get("response_private"), str)
                or (vote is not None and type(vote) is not bool)
                or vote != parse_vote(row["response_private"])
                or type(row.get("output_tokens")) is not int or not 0 <= row["output_tokens"] <= 64):
            raise ValueError("P13 relevance checkpoint mismatch")
        if index in result:
            raise ValueError("duplicate P13 relevance checkpoint")
        result[index] = row
    return result


def judge(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P13 relevance model execution not authorized")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu or args.physical_gpu not in {"0", "1"}:
        raise RuntimeError("P13 relevance visible GPU mismatch")
    if (args.family not in {"qwen", "gemma"} or args.family not in str(args.model).lower()
            or args.model.name != args.model_revision or args.batch_items < 1
            or args.max_model_len <= 64 or not 0 < args.gpu_memory_utilization <= 0.8):
        raise ValueError("invalid P13 relevance judge configuration")
    manifest, jobs = load_jobs(args.out)
    if manifest.get("unresolved_placeholders_checked") is not True:
        raise ValueError("P13 relevance source history placeholder check is missing")
    directory = args.out / args.family
    directory.mkdir(exist_ok=True, mode=0o700)
    rows_dir = directory / "rows_private"
    rows_dir.mkdir(exist_ok=True, mode=0o700)
    config = {"stage": "p13_relevance_judge", "family": args.family, "model_revision": args.model_revision,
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
            raise RuntimeError("P13 relevance family already running") from None
        path = directory / "manifest_private.json"
        if path.exists():
            if read_json(path) != config:
                raise ValueError("P13 relevance judge configuration differs")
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
            raise ValueError("P13 relevance judge context overflow")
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
                raise ValueError("P13 relevance generation incomplete")
            ensure_gpu_headroom(args.physical_gpu)
            for index, reply in zip(indices, replies, strict=True):
                if (not isinstance(reply.get("text"), str) or type(reply.get("output_tokens")) is not int
                        or not 0 <= reply["output_tokens"] <= 64):
                    raise ValueError("invalid P13 relevance response")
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
                    raise RuntimeError("P13 relevance checkpoint attempts exhausted")
        if len(completed(rows_dir, jobs, args.family)) != len(jobs):
            raise ValueError("P13 relevance judgments incomplete")
        print(json.dumps({"phase": "complete", "jobs": len(jobs)}))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    for name in ("items", "source-run", "original-model", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--code-commit", required=True)
    prep.add_argument("--expected-total", type=int, default=395)
    prep.add_argument("--expected-changed", type=int, default=146)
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
