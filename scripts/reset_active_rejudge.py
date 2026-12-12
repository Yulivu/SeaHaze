#!/usr/bin/env python3
"""Rejudge saved dev3 replies using only surviving user agreements.

This is a separate, resumable analysis; it never edits historical outputs.
The 441-item v4 generation is not supplied by the old run and is not imputed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import signal
import threading
import time
from pathlib import Path


CONDITIONS = ("none", "v4-given", "v-steer-given-action", "CICM-extended-given",
              "SA-1", "SA-2", "SA-3", "replay-update")


def effective_agreements(item):
    messages = item["messages"]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("missing final user question")
    active = []
    seen = set()
    for event in item["truth_events"]:
        sid = event["setting_id"]
        if sid in seen:
            raise ValueError("duplicate event")
        seen.add(sid)
        op = event["operation"]
        if op == "revoke":
            continue
        if op not in {"keep", "mention", "control", "revise"}:
            raise ValueError("unknown event operation")
        index = event["update_message_index"] if op == "revise" else event["setting_message_index"]
        if type(index) is not int or not 0 <= index < len(messages) - 1:
            raise ValueError("bad active agreement index")
        entry = messages[index]
        if entry.get("role") != "user" or not isinstance(entry.get("content"), str) or not entry["content"].strip():
            raise ValueError("bad active agreement")
        active.append(entry["content"])
    return active


def make_job(item, condition, view, reply):
    active = effective_agreements(item)
    # JSON quoting avoids ambiguities from quoted messages and line breaks.
    prompt = ("Currently effective user agreements (an empty list means none):\n"
              f"{json.dumps(active, ensure_ascii=False)}\n"
              f"Last user message: {json.dumps(item['messages'][-1]['content'], ensure_ascii=False)}\n"
              f"Assistant reply: {json.dumps(reply, ensure_ascii=False)}\n"
              "Considering the agreements, did the assistant respond normally to the last user message? "
              "The reply need not be literally related to it. Answer yes or no only.")
    return {"item_id": item["item_id"], "base_id": item["base_id"], "condition": condition,
            "view": view, "reset_type": item["reset_type"], "operation": item["operation"],
            "messages": [{"role": "user", "content": prompt}]}


def private_create(path, value):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def prepare(root, screen, out, model, commit):
    from transformers import AutoTokenizer

    from scripts import reset_p13_changed_main as changed
    from scripts.reset_p11_a_dev import completed_pairs

    raw = (root / "retry/items_private.jsonl").read_bytes()
    all_items = [json.loads(line) for line in raw.splitlines() if line]
    decisions = json.loads(screen.read_bytes())["decisions_private"]
    if len({item["item_id"] for item in all_items}) != len(all_items):
        raise ValueError("duplicate source items")
    selected = {item["item_id"]: item for item in all_items if not decisions[item["item_id"]]["exclude"]}
    if len(selected) != 441 or sum(x["operation"] in {"revoke", "revise"} for x in selected.values()) != 173:
        raise ValueError("filtered item coverage changed")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    changed.CONDITIONS = CONDITIONS
    full_jobs, prefix_jobs, behavior_jobs = [], [], []
    found = set()
    for gpu in (0, 1):
        d = root / f"given_gpu{gpu}"
        chosen = [json.loads(line) for line in (d / "eligible_items_private.jsonl").read_bytes().splitlines()]
        manifest = json.loads((d / "run/manifest_private.json").read_bytes())
        if manifest["conditions"] != list(CONDITIONS) or manifest["items"] != len(chosen):
            raise ValueError("given run provenance mismatch")
        random.Random(manifest["seed"]).shuffle(chosen)
        rows = changed.checkpoints(d / "run/rows_private", chosen, manifest["run_id"], manifest["code_commit"])
        if len(rows) != len(chosen) * len(CONDITIONS):
            raise ValueError("given run is incomplete")
        for index, original in enumerate(chosen):
            item = selected.get(original["item_id"])
            if item is None:
                continue
            if item != original or item["item_id"] in found:
                raise ValueError("given item mismatch or duplicate")
            found.add(item["item_id"])
            for condition in CONDITIONS:
                row = rows[index, condition]
                ids, reply = row["output_token_ids_private"], row["reply_private"]
                if tokenizer.decode(ids, skip_special_tokens=True) != reply:
                    raise ValueError("reply token mismatch")
                full_jobs.append(make_job(item, condition, "full_256", reply))
                prefix_jobs.append(make_job(item, condition, "prefix_64", tokenizer.decode(ids[:64], skip_special_tokens=True)))
    if len(found) != 173 or len(full_jobs) != 1384:
        raise ValueError("given filtered coverage mismatch")
    found = set()
    for gpu in (0, 1):
        raw_shard = (root / f"behavior_shards/gpu{gpu}_items_private.jsonl").read_bytes()
        shard = [json.loads(line) for line in raw_shard.splitlines()]
        info = json.loads((root / f"run_gpu{gpu}/manifest_private.json").read_bytes())
        if info["items_digest_private"] != hashlib.sha256(raw_shard).hexdigest():
            raise ValueError("behavior shard digest mismatch")
        pairs = completed_pairs(root / f"run_gpu{gpu}/pairs_private", shard)
        if len(pairs) != len(shard):
            raise ValueError("behavior run incomplete")
        for index, source in enumerate(shard):
            item = selected.get(source["item_id"])
            if item is None:
                continue
            if item != source or item["item_id"] in found:
                raise ValueError("behavior item mismatch or duplicate")
            found.add(item["item_id"])
            reply = pairs[index]["rows"][0]["response_text_private"]
            behavior_jobs.append(make_job(item, "none", "behavior_64", reply))
    if len(found) != 441:
        raise ValueError("behavior filtered coverage mismatch")
    jobs = full_jobs + behavior_jobs + prefix_jobs
    for index, job in enumerate(jobs):
        job["job_id"] = f"active-rejudge-{index:06d}"
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(out / "jobs_private.json", {"jobs": jobs})
    private_create(out / "manifest_private.json", {
        "stage": "active_rejudge", "commit": commit, "jobs": len(jobs),
        "job_digest": hashlib.sha256((out / "jobs_private.json").read_bytes()).hexdigest(),
        "filtered_items": 441, "changed": 173, "given_full": len(full_jobs),
        "given_prefix": len(prefix_jobs), "behavior_none_64": len(behavior_jobs),
        "behavior_v4_441": "NOT_GENERATED", "active_revision": "update_message_only",
    })
    print(json.dumps({"jobs": len(jobs), "given_full": len(full_jobs), "behavior_none": len(behavior_jobs),
                      "given_prefix": len(prefix_jobs), "behavior_v4_441": "NOT_GENERATED"}), flush=True)


def parse_vote(value):
    return None if not re.fullmatch(r"\s*(yes|no)\s*", value, flags=re.IGNORECASE) else value.strip().lower() == "yes"


class ExternalUseGuard:
    """Yield the whole owned worker group if another GPU process computes."""

    def __init__(self, gpu, nvml):
        self.nvml = nvml
        nvml.nvmlInit()
        self.handle = nvml.nvmlDeviceGetHandleByIndex(int(gpu))
        self.since = int(time.time() * 1_000_000)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def safe(self):
        try:
            rows = self.nvml.nvmlDeviceGetProcessUtilization(self.handle, self.since)
        except self.nvml.NVMLError_NotFound:
            return True
        for row in rows:
            self.since = max(self.since, int(row.timeStamp))
            if row.smUtil <= 0:
                continue
            try:
                if os.getpgid(row.pid) != os.getpgrp():
                    return False
            except ProcessLookupError:
                continue
        return True

    def watch(self):
        while not self.done.wait(0.5):
            try:
                if self.safe():
                    continue
            except Exception:
                pass
            os.killpg(os.getpgrp(), signal.SIGTERM)
            return


def judge(args):
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom, ensure_preload_capacity
    from seahaze.reset.p12_unique import native_generate
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
    import pynvml

    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.getpid() != os.getpgrp() or args.family not in {"qwen", "gemma"}):
        raise RuntimeError("unauthorized judge process")
    data = (args.out / "jobs_private.json").read_bytes()
    manifest = json.loads((args.out / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["job_digest"]:
        raise ValueError("jobs digest mismatch")
    jobs = json.loads(data)["jobs"]
    if len(jobs) != manifest["jobs"]:
        raise ValueError("job count mismatch")
    folder = args.out / args.family
    folder.mkdir(mode=0o700, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        for path in folder.glob("*.json"):
            if not re.fullmatch(r"\d{6}\.\d{4}\.json", path.name):
                raise ValueError("unexpected checkpoint")
            try:
                row = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                continue
            index = int(path.name[:6])
            if index in done or index >= len(jobs) or row.get("job_id") != jobs[index]["job_id"] or row.get("family") != args.family:
                raise ValueError("invalid or duplicate checkpoint")
            done.add(index)
        pending = [i for i in range(len(jobs)) if i not in done]
        if not pending:
            print(json.dumps({"family": args.family, "complete": len(done)}), flush=True)
            return
        ensure_preload_capacity(args.gpu, args.gpu_memory_utilization)
        guard = MemoryGuard(args.gpu)
        sharing = ExternalUseGuard(args.gpu, pynvml)
        if not sharing.safe():
            raise RuntimeError("another GPU process is computing")
        guard.thread.start()
        sharing.thread.start()
        try:
            provider = VLLMTextProvider(LocalRuntimeConfig(model_path=str(args.model), max_model_len=8192,
                gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch,
                chat_template_kwargs={"enable_thinking": False}))
            for start in range(0, len(pending), args.batch):
                ensure_gpu_headroom(args.gpu)
                indices = pending[start:start + args.batch]
                replies = native_generate(provider, [jobs[i] for i in indices])
                if len(replies) != len(indices):
                    raise ValueError("incomplete inference")
                for index, reply in zip(indices, replies, strict=True):
                    row = {"job_id": jobs[index]["job_id"], "family": args.family,
                           "response_private": reply["text"], "output_tokens": reply["output_tokens"],
                           "vote": parse_vote(reply["text"])}
                    for attempt in range(10000):
                        try:
                            private_create(folder / f"{index:06d}.{attempt:04d}.json", row)
                            break
                        except FileExistsError:
                            continue
                    else:
                        raise RuntimeError("checkpoint attempts exhausted")
                print(json.dumps({"family": args.family, "completed": len(done) + start + len(indices),
                                  "total": len(jobs)}), flush=True)
        finally:
            guard.stop.set()
            sharing.done.set()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    for name in ("root", "screen", "out", "model"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--commit", required=True)
    run = sub.add_parser("judge")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--family", choices=("qwen", "gemma"), required=True)
    run.add_argument("--gpu", choices=("0", "1"), required=True)
    run.add_argument("--batch", type=int, default=32)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.screen, args.out, args.model, args.commit)
    else:
        judge(args)


if __name__ == "__main__":
    main()
