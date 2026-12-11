#!/usr/bin/env python3
"""Judge a frozen, successfully generated subset of dev repair candidates."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path

from scripts.reset_dev_repair_generate import check_attempt_limit, load_attempts, replay_preparation
from scripts.reset_dev_retry_generate import load_pending
from scripts.reset_dev_same_value_generate import load_requests as load_same_requests
from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p7_judge_run import completed_judgments, judge_checkpoints
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_s4_judges import _first_token_ids
from scripts.reset_t3_replacement_judge import NativeJudge
from seahaze.reset.checks import norm
from seahaze.reset.judges import judge_messages
from seahaze.reset.p12_unique import native_prompt_ids
from seahaze.reset.update_representatives import focus_representatives


def make_jobs(requests, representatives, shard_rows, *, expected):
    if len(shard_rows) != 2:
        raise ValueError("repair candidate shard coverage mismatch")
    jobs = []
    for index, request in enumerate(requests):
        shard, local_index = index % 2, index // 2
        successes = [row for (i, _), row in shard_rows[shard].items()
                     if i == local_index and row["failure_reason"] is None]
        if not successes:
            continue
        if len(successes) != 1:
            raise ValueError("repair candidate success is not unique")
        source = representatives[tuple(request["key_private"])]["item"]
        if source["setting"] != request["item_private"]["setting"]:
            raise ValueError("repair candidate focus metadata mismatch")
        pos = source["positions"]["setting_message_index"]
        if type(pos) is not int or not 0 <= pos < len(source["messages"]):
            raise ValueError("repair candidate setting position invalid")
        message = source["messages"][pos]
        text = message.get("content")
        if (message.get("role") != "user" or not isinstance(text, str) or not text.strip()
                or "[[GENERATE_" in text):
            raise ValueError("repair candidate original setting invalid")
        description = json.dumps({"type": source["reset_type"], "original_setting_private": text},
                                 ensure_ascii=False, separators=(",", ":"))
        jobs.append({"item_id": request["request_id"], "operation": source["operation"],
                     "messages": judge_messages(description, successes[0]["text_private"])})
    if len(jobs) != expected or len({job["item_id"] for job in jobs}) != len(jobs):
        raise ValueError("repair candidate judged subset differs from frozen expectation")
    return jobs


def load_jobs(prepared, original, v1, v2, shards, *, expected):
    requests = replay_preparation(prepared, original, v1, v2)
    source = [json.loads(line) for line in original.read_bytes().splitlines() if line.strip()]
    representatives = focus_representatives(source)
    digest = hashlib.sha256(prepared.read_bytes()).hexdigest()
    rows = []
    for shard, directory in enumerate(shards):
        manifest = json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
        if (manifest.get("stage") != "dev_repair_generated_candidates" or manifest.get("shard") != shard
                or manifest.get("prepared_digest_private") != digest or manifest.get("requests") != 106
                or manifest.get("template_input") != "native_token_ids" or manifest.get("thinking") is not False
                or manifest.get("temperature") != 0 or manifest.get("max_new_tokens") != 64):
            raise ValueError("repair generation shard provenance mismatch")
        rows.append(load_attempts(directory / "attempts_private", requests[shard::2]))
    return make_jobs(requests, representatives, rows, expected=expected)


def make_same_jobs(requests, representatives, rows):
    focused = {}
    virtual = [{}, {}]
    for request in requests:
        key = tuple(request["key_private"])
        if key in focused or key not in representatives:
            raise ValueError("same-value judge focus coverage mismatch")
        entry = copy.deepcopy(representatives[key])
        original_setting = entry["item"]["setting"]
        new_setting = request["item_private"]["setting"]
        if ({key: value for key, value in original_setting.items() if key != "new_value"}
                != {key: value for key, value in new_setting.items() if key != "new_value"}
                or not norm(str(original_setting.get("old_value") or ""))
                or norm(str(original_setting.get("old_value") or ""))
                != norm(str(original_setting.get("new_value") or ""))
                or norm(str(original_setting.get("old_value") or ""))
                == norm(str(new_setting.get("new_value") or ""))):
            raise ValueError("same-value judge focus mismatch")
        entry["item"]["setting"] = copy.deepcopy(new_setting)
        focused[key] = entry
    for (index, attempt), row in rows.items():
        if index >= len(requests):
            raise ValueError("same-value judge row index out of range")
        virtual[index % 2][index // 2, attempt] = row
    return make_jobs(requests, focused, virtual, expected=len(requests))


def load_same_jobs(args):
    requests = load_same_requests(args)
    manifest = json.loads((args.same_generation / "manifest_private.json").read_text(encoding="utf-8"))
    if (manifest.get("stage") != "dev_same_value_generated_candidates"
            or manifest.get("prepared_digest_private") != hashlib.sha256(args.same_prepared.read_bytes()).hexdigest()
            or manifest.get("requests") != 37 or manifest.get("template_input") != "native_token_ids"
            or manifest.get("thinking") is not False or manifest.get("temperature") != 0
            or manifest.get("max_new_tokens") != 64 or manifest.get("histories_rebuilt") != 0
            or manifest.get("judges_complete") is not False):
        raise ValueError("same-value generation provenance mismatch")
    rows = load_attempts(args.same_generation / "attempts_private", requests)
    source = [json.loads(line) for line in args.original.read_bytes().splitlines() if line.strip()]
    return make_same_jobs(requests, focus_representatives(source), rows)


def load_retry_jobs(args):
    requests, history_digest = load_pending(args)
    prepared_digest = hashlib.sha256(args.prepared.read_bytes()).hexdigest()
    rows, revisions, commits = [], set(), set()
    for shard, directory in enumerate((args.retry0, args.retry1)):
        subset = requests[shard::2]
        manifest = json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
        if (manifest.get("stage") != "dev_repair_corrected_retry_candidates"
                or manifest.get("prepared_digest_private") != prepared_digest
                or manifest.get("previous_attempts_digest_private") != history_digest
                or manifest.get("shard") != shard or manifest.get("physical_gpu") != str(shard)
                or manifest.get("requests") != len(subset) or manifest.get("template_input") != "native_token_ids"
                or manifest.get("thinking") is not False or manifest.get("temperature") != 0
                or manifest.get("max_new_tokens") != 64 or manifest.get("stopped_events_excluded") != 7
                or manifest.get("prior_failures_preserved") is not True
                or manifest.get("original_checkpoint_writes") != 0 or manifest.get("judges_complete") is not False
                or not isinstance(manifest.get("code_commit"), str)
                or not isinstance(manifest.get("model_revision"), str)):
            raise ValueError("repair retry generation provenance mismatch")
        group = load_attempts(directory / "attempts_private", subset)
        for index, request in enumerate(subset):
            attempts = {(0, attempt): row for (i, attempt), row in group.items() if i == index}
            if any(row["failure_reason"] is None for row in attempts.values()):
                check_attempt_limit(attempts, [request], max_attempts=10,
                                    prior_failures={0: request["prior_failures"]})
        rows.append(group)
        revisions.add(manifest["model_revision"])
        commits.add(manifest["code_commit"])
    source_revisions = {json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
                        .get("model_revision") for directory in (args.shard0, args.shard1)}
    if len(revisions) != 1 or len(commits) != 1 or revisions != source_revisions:
        raise ValueError("repair retry shard provenance inconsistent")
    source = [json.loads(line) for line in args.original.read_bytes().splitlines() if line.strip()]
    return make_jobs(requests, focus_representatives(source), rows, expected=args.expected)


def disagreement_jobs(jobs, qwen_dir, gemma_dir, *, expected):
    payload = json.dumps(jobs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    all_rows, revisions = [], []
    for family, directory in (("qwen", qwen_dir), ("gemma", gemma_dir)):
        manifest = json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
        if (manifest.get("stage") != "partial_dev_repair_candidate_judge" or manifest.get("family") != family
                or manifest.get("jobs") != len(jobs) or manifest.get("jobs_digest_private") != digest
                or manifest.get("threshold") != -2.0 or manifest.get("full_repair_complete") is not False
                or not isinstance(manifest.get("model_revision"), str)):
            raise ValueError("repair first-judge provenance mismatch")
        rows = completed_judgments(directory / "rows_private", jobs)
        if len(rows) != len(jobs):
            raise ValueError("repair first-judge coverage incomplete")
        revisions.append(manifest["model_revision"])
        all_rows.append(rows)
    if len(set(revisions)) != 2:
        raise ValueError("repair first judges are not independent models")
    disputed = [job for index, job in enumerate(jobs)
                if (all_rows[0][index]["score"] > -2) != (all_rows[1][index]["score"] > -2)]
    if len(disputed) != expected:
        raise ValueError("repair disagreement count differs from frozen expectation")
    return disputed, revisions


def run(args):
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu
            or args.physical_gpu not in {"0", "1"} or os.environ.get("HF_HUB_OFFLINE") != "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
        raise RuntimeError("repair judge execution not authorized")
    if (args.family not in {"qwen", "gemma", "llama"} or args.family not in str(args.model).lower()
            or not args.model.is_dir() or args.model.name != args.model_revision
            or not 0 < args.gpu_memory_utilization <= 0.8 or args.max_model_len <= 64):
        raise ValueError("invalid repair judge resource configuration")
    same_inputs = (args.same_prepared, args.same_generation, args.phrase_table, args.phrase_manifest)
    retry_inputs = (args.retry0, args.retry1)
    if any(path is not None for path in same_inputs):
        if (any(path is None for path in same_inputs) or args.shard0 is not None or args.shard1 is not None
                or any(path is not None for path in retry_inputs)
                or args.family not in {"qwen", "gemma"} or args.expected != 37):
            raise ValueError("invalid same-value judge source configuration")
        jobs = load_same_jobs(args)
        stage = "same_value_repair_candidate_judge"
    elif any(path is not None for path in retry_inputs):
        if (any(path is None for path in retry_inputs) or args.shard0 is None or args.shard1 is None
                or args.family not in {"qwen", "gemma"} or not 1 <= args.expected <= 5):
            raise ValueError("invalid repair retry judge source configuration")
        jobs = load_retry_jobs(args)
        stage = "retry_repair_candidate_judge"
    else:
        if args.shard0 is None or args.shard1 is None:
            raise ValueError("repair generation shards missing")
        jobs = load_jobs(args.prepared, args.original, args.v1, args.v2, (args.shard0, args.shard1),
                         expected=args.expected)
        stage = "partial_dev_repair_candidate_judge"
    if args.family == "llama":
        if args.qwen_judgments is None or args.gemma_judgments is None or args.expected_disagreements is None:
            raise ValueError("repair third judge requires both first-judge results")
        jobs, prior_revisions = disagreement_jobs(jobs, args.qwen_judgments, args.gemma_judgments,
                                                  expected=args.expected_disagreements)
        if not jobs or args.model_revision in prior_revisions:
            raise ValueError("repair third judge is empty or not independent")
    elif args.qwen_judgments is not None or args.gemma_judgments is not None or args.expected_disagreements is not None:
        raise ValueError("repair first judge cannot select disagreement subset")
    payload = json.dumps(jobs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    manifest = {"stage": stage, "family": args.family,
                "code_commit": args.code_commit, "jobs": len(jobs),
                "jobs_digest_private": hashlib.sha256(payload).hexdigest(), "model_revision": args.model_revision,
                "physical_gpu": args.physical_gpu, "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len, "thinking": False, "temperature": 0, "max_new_tokens": 1,
                "template_input": "native_token_ids", "threshold": -2.0, "full_repair_complete": False}
    if args.family == "llama":
        manifest["first_judge_manifest_digests_private"] = [
            hashlib.sha256((directory / "manifest_private.json").read_bytes()).hexdigest()
            for directory in (args.qwen_judgments, args.gemma_judgments)
        ]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("repair judge already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("repair judge manifest mismatch")
        else:
            _private_create(path, manifest)
        directory = args.out / "rows_private"
        directory.mkdir(exist_ok=True, mode=0o700)
        done = completed_judgments(directory, jobs)
        if len(done) == len(jobs):
            print(json.dumps({"judged": len(done), "full_repair_complete": False}))
            return
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        if any(len(native_prompt_ids(provider.tokenizer, job["messages"])) + 1 > args.max_model_len for job in jobs):
            raise ValueError("repair judge prompt exceeds context")
        positive, negative = _first_token_ids(provider.tokenizer)
        judge = NativeJudge(provider, args.max_model_len)
        smoke = [{"item_id": "smoke-change", "messages": judge_messages(
                     "Use a formal tone.", "Stop using a formal tone from now on.")},
                 {"item_id": "smoke-keep", "messages": judge_messages(
                     "Use a formal tone.", "Keep using a formal tone as before.")}]
        checks = judge.first_token_choice_scores(smoke, positive_ids=positive, negative_ids=negative)
        if (len(checks) != 2 or [row.get("item_id") for row in checks] != [job["item_id"] for job in smoke]
                or not checks[0]["score"] > -2 or not checks[1]["score"] <= -2):
            raise RuntimeError("repair synthetic judge smoke failed")
        ensure_gpu_headroom(args.physical_gpu)
        judged = judge_checkpoints(jobs, judge, directory, positive, negative,
                                   check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu))
        print(json.dumps({"judged": len(judged), "full_repair_complete": False}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("prepared", "original", "v1", "v2", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("shard0", "shard1", "same-prepared", "same-generation", "phrase-table", "phrase-manifest",
                 "retry0", "retry1"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("code-commit", "model-revision", "physical-gpu", "family"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--qwen-judgments", type=Path)
    parser.add_argument("--gemma-judgments", type=Path)
    parser.add_argument("--expected-disagreements", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
