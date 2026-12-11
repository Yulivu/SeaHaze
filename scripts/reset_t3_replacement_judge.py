#!/usr/bin/env python3
"""Judge reconstructed T3 updates using the P7 two-family protocol."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from scripts.reset_p7_generate_updates import ensure_preload_capacity
from scripts.reset_p7_judge_run import judge_checkpoints
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_s4_judges import _first_token_ids
from scripts.reset_t3_replacement_generate import checkpoints, verify_preparation
from seahaze.reset.judges import judge_messages
from seahaze.reset.p12_unique import native_prompt_ids
from seahaze.reset.t3_replacement import resolve_replacements


def judge_jobs(prepared, generation, v1, v2, phrases):
    candidates, updates = verify_preparation(prepared, v1, v2, phrases)
    manifest = json.loads((generation / "manifest_private.json").read_text())
    digest = hashlib.sha256((prepared / "manifest_private.json").read_bytes()).hexdigest()
    if (manifest.get("stage") != "t3_update_generation" or manifest.get("prepared_digest_private") != digest
            or manifest.get("template_input") != "native_token_ids" or manifest.get("thinking") is not False
            or manifest.get("temperature") != 0 or manifest.get("max_new_tokens") != 64
            or manifest.get("jobs") != len(updates)):
        raise ValueError("T3 update generation provenance mismatch")
    found = checkpoints(generation / "attempts_private", updates, candidates)
    generated = {}
    for index, job in enumerate(updates):
        successes = [row for (i, _), row in found.items() if i == index and row["failure_reason"] is None]
        if len(successes) != 1:
            raise ValueError("T3 update generation incomplete")
        generated[job["item_id"]] = successes[0]["text_private"]
    resolved = resolve_replacements(candidates, generated)
    if json.loads((generation / "resolved_private.json").read_text()) != {"items": resolved}:
        raise ValueError("T3 resolved output differs from checkpoints")
    jobs = []
    for item in resolved:
        positions = item["positions"]
        setting = item["messages"][positions["setting_message_index"]]["content"]
        update = item["messages"][positions["update_message_index"]]["content"]
        description = json.dumps({"type": "T3", "original_setting_private": setting},
                                 ensure_ascii=False, separators=(",", ":"))
        jobs.append({"item_id": item["item_id"], "operation": "revise",
                     "messages": judge_messages(description, update)})
    return resolved, jobs


class NativeJudge:
    """Apply the historical first-token P7 score to native prompt token IDs."""

    def __init__(self, provider, max_model_len):
        self.provider = provider
        self.max_model_len = max_model_len

    def first_token_choice_scores(self, jobs, *, positive_ids, negative_ids):
        if not positive_ids or not negative_ids or positive_ids & negative_ids:
            raise ValueError("invalid T3 yes/no token classes")
        prompts = [{"prompt_token_ids": native_prompt_ids(self.provider.tokenizer, job["messages"])} for job in jobs]
        if any(len(prompt["prompt_token_ids"]) + 1 > self.max_model_len for prompt in prompts):
            raise ValueError("T3 judge prompt exceeds context")
        params = self.provider.SamplingParams(max_tokens=1, temperature=0,
                                              logprob_token_ids=sorted(positive_ids | negative_ids))
        outputs = self.provider.llm.generate(prompts, params, use_tqdm=False)
        if len(outputs) != len(jobs):
            raise ValueError("T3 judge output coverage mismatch")
        rows = []
        for job, output in zip(jobs, outputs, strict=True):
            completion = output.outputs[0]
            if len(completion.token_ids) != 1 or not completion.logprobs:
                raise ValueError("T3 judge first-token output missing")
            values = {int(key): float(value.logprob if hasattr(value, "logprob") else value)
                      for key, value in completion.logprobs[0].items()}
            if not positive_ids & values.keys() or not negative_ids & values.keys():
                raise ValueError("T3 judge logprob classes missing")
            score = (max(values[value] for value in positive_ids if value in values)
                     - max(values[value] for value in negative_ids if value in values))
            if not math.isfinite(score):
                raise ValueError("T3 judge score not finite")
            rows.append({"item_id": job["item_id"], "score": score})
        return rows


def run(args):
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu or args.physical_gpu not in {"0", "1"}):
        raise RuntimeError("T3 judge execution not authorized")
    if (args.family not in {"qwen", "gemma"} or args.family not in str(args.model).lower()
            or args.model.name != args.model_revision or not 0 < args.gpu_memory_utilization <= 0.8
            or args.max_model_len <= 64):
        raise ValueError("invalid T3 judge resource configuration")
    resolved, jobs = judge_jobs(args.prepared, args.generation, args.v1, args.v2, args.phrase_table)
    payload = json.dumps(jobs, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    manifest = {"stage": "t3_replacement_judge", "family": args.family, "code_commit": args.code_commit,
                "model_revision": args.model_revision, "jobs": len(jobs),
                "jobs_digest_private": hashlib.sha256(payload).hexdigest(), "physical_gpu": args.physical_gpu,
                "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
                "template_input": "native_token_ids", "thinking": False, "temperature": 0,
                "max_new_tokens": 1, "threshold": -2.0}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("T3 judge already running") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError("T3 judge manifest mismatch")
        else:
            _private_create(path, manifest)
        if (args.out / "summary_private.json").exists():
            raise ValueError("T3 judge already complete")
        ensure_gpu_headroom(args.physical_gpu)
        ensure_preload_capacity(args.physical_gpu, args.gpu_memory_utilization)
        from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=str(args.model), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
            chat_template_kwargs={"enable_thinking": False},
        ))
        ensure_gpu_headroom(args.physical_gpu)
        positive, negative = _first_token_ids(provider.tokenizer)
        rows = judge_checkpoints(jobs, NativeJudge(provider, args.max_model_len), args.out / "rows_private",
                                 positive, negative, check_gpu=lambda: ensure_gpu_headroom(args.physical_gpu))
        summary = {"stage": "t3_judge_complete", "family": args.family, "items": len(resolved),
                   "yes": sum(row["score"] > -2 for row in rows)}
        _private_create(args.out / "summary_private.json", summary)
        print(json.dumps({"items": len(rows), "yes": sum(row["score"] > -2 for row in rows)}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("v1", "v2", "phrase-table", "prepared", "generation", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("code-commit", "model-revision", "physical-gpu", "family"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
