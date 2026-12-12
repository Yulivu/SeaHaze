#!/usr/bin/env python3
"""Build and score the specified non-hard-registration 8-by-8 pair pool."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from scripts.reset_active_rejudge import ExternalUseGuard, private_create


def pool_from_rows(rows, limit=8):
    if limit < 1 or any(not 0 <= row["p_y"] <= 1 or not 0 <= row["p_x"] <= 1 for row in rows):
        raise ValueError("invalid detector probabilities")
    if len({row["index"] for row in rows}) != len(rows):
        raise ValueError("duplicate message position")
    updates = sorted(rows, key=lambda x: (-(1 - x["p_x"]), x["index"]))[:limit]
    pairs = []
    for update in updates:
        earlier = sorted((x for x in rows if x["index"] < update["index"]),
                         key=lambda x: (-x["p_y"], x["index"]))[:limit]
        pairs.extend((old["index"], update["index"]) for old in earlier)
    return pairs


def pair_prompt(old, update):
    prompt = ("Two messages were written by the same user at different times. "
              "Using only these two user messages, classify the later message's relationship to the earlier one.\n"
              f"Earlier user message: {json.dumps(old, ensure_ascii=False)}\n"
              f"Later user message: {json.dumps(update, ensure_ascii=False)}\n"
              "A: cancels the earlier standing request.\n"
              "B: modifies the earlier standing request.\n"
              "C: merely mentions it without cancelling or modifying it.\n"
              "D: unrelated or none of the above.\nAnswer with exactly one letter.")
    return [{"role": "user", "content": prompt}]


def build(args):
    from scripts.reset_p13_detector_engine import load_checkpoints, prepare_histories

    raw = (args.source / "retry/items_private.jsonl").read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line]
    decision = json.loads(args.screen.read_bytes())["decisions_private"]
    retained = [item for item in items if not decision[item["item_id"]]["exclude"]
                and item["operation"] in {"revoke", "revise", "mention"}]
    if len(retained) != 293:
        raise ValueError("unexpected filtered focus coverage")
    histories, mapping = prepare_histories(items)
    by_id = {h["history_id"]: h for h in histories}
    position_rows = {}
    for gpu in (0, 1):
        directory = args.source / f"detector_gpu{gpu}"
        manifest = json.loads((directory / "manifest_private.json").read_bytes())
        if manifest["items_digest_private"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("detector input digest mismatch")
        shard = histories[gpu::2]
        _, positions = load_checkpoints(directory / "rows_private", shard, "dev3-detector",
                                         manifest["code_commit"], manifest["model_revision"])
        if any(n != len(history["user_indices"]) for history, n in zip(shard, positions, strict=True)):
            raise ValueError("detector shard incomplete")
        for path in (directory / "rows_private").glob("*.json"):
            try:
                row = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                continue
            index, step = row["history_index"], row["step"]
            history = shard[index]
            key = history["history_id"], step
            if key in position_rows:
                raise ValueError("duplicate detector row")
            probabilities = row["probabilities"]
            position_rows[key] = {"index": row["message_index"], "p_y": probabilities["Y"], "p_x": probabilities["X"]}
    jobs = []
    hits = Counter()
    for item in retained:
        history = by_id[mapping[item["item_id"]]]
        probabilities = [position_rows[history["history_id"], step] for step in range(len(history["user_indices"]))]
        pairs = pool_from_rows(probabilities)
        if len(pairs) > 64 or len(set(pairs)) != len(pairs):
            raise ValueError("bad candidate pool")
        focus = (item["positions"]["setting_message_index"], item["positions"]["update_message_index"])
        if item["operation"] != "mention":
            hits["changed"] += 1
            hits["oracle"] += focus in pairs
            hits[f'oracle_R{item["r_count"]}'] += focus in pairs
            hits[f'total_R{item["r_count"]}'] += 1
        messages = history["messages"]
        entries = [{"old_index": i, "update_index": j,
                    "messages": pair_prompt(messages[i]["content"], messages[j]["content"])} for i, j in pairs]
        jobs.append({"item_id": item["item_id"], "base_id": item["base_id"], "operation": item["operation"],
                     "reset_type": item["reset_type"], "r_count": item["r_count"],
                     "focus_pair": list(focus), "pairs": entries})
    os.umask(0o077)
    args.out.mkdir(mode=0o700, exist_ok=False)
    private_create(args.out / "jobs_private.json", {"items": jobs})
    private_create(args.out / "manifest_private.json", {"stage": "pair_pool", "code_commit": args.commit,
                   "items": len(jobs), "changed": hits["changed"], "mention": 120,
                   "pool_oracle": dict(hits), "source_digest": hashlib.sha256(raw).hexdigest(),
                   "jobs_digest": hashlib.sha256((args.out / "jobs_private.json").read_bytes()).hexdigest(),
                   "pair_input": "two_user_messages_only", "maximum_pairs": 64})
    print(json.dumps({"items": len(jobs), "pool": dict(hits)}), flush=True)


def normalized_scores(logprobs, ids):
    values = [float(logprobs[index].logprob if hasattr(logprobs[index], "logprob") else logprobs[index]) for index in ids]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite choice logprob")
    weights = [math.exp(x - max(values)) for x in values]
    return [x / sum(weights) for x in weights]


def infer(args):
    import pynvml
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom, ensure_preload_capacity
    from seahaze.reset.p12_unique import native_prompt_ids
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

    if (not args.execute or args.batch < 1 or not 0 < args.gpu_memory_utilization <= .7
            or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or os.getpid() != os.getpgrp()):
        raise RuntimeError("unauthorized or unisolated GPU worker")
    raw = (args.out / "jobs_private.json").read_bytes()
    manifest = json.loads((args.out / "manifest_private.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != manifest["jobs_digest"]:
        raise ValueError("candidate digest mismatch")
    jobs = json.loads(raw)["items"]
    directory = args.out / f"gpu{args.gpu}"
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        for p in directory.glob("*.json"):
            match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", p.name)
            if match is None:
                raise ValueError("invalid checkpoint name")
            try:
                row = json.loads(p.read_bytes())
            except json.JSONDecodeError:
                continue
            i = int(match.group(1))
            if (i in done or i >= len(jobs) or i % 2 != int(args.gpu) or row["item_id"] != jobs[i]["item_id"]
                    or row.get("jobs_digest") != manifest["jobs_digest"]
                    or row.get("model_revision") != args.model.name
                    or len(row["pairs"]) != len(jobs[i]["pairs"])):
                raise ValueError("candidate checkpoint mismatch")
            for pair, expected in zip(row["pairs"], jobs[i]["pairs"], strict=True):
                p = pair["probabilities"]
                if (pair["old_index"] != expected["old_index"] or pair["update_index"] != expected["update_index"]
                        or len(p) != 4 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in p)
                        or abs(sum(p) - 1) > 1e-6 or abs(pair["change_probability"] - p[0] - p[1]) > 1e-6):
                    raise ValueError("invalid pair score checkpoint")
            done.add(i)
        pending = [i for i in range(len(jobs)) if i % 2 == int(args.gpu) and i not in done]
        if not pending:
            return
        ensure_preload_capacity(args.gpu, args.gpu_memory_utilization)
        guard = MemoryGuard(args.gpu)
        sharing = ExternalUseGuard(args.gpu, pynvml)
        if not sharing.safe():
            raise RuntimeError("another GPU process is computing")
        guard.thread.start(); sharing.thread.start()
        try:
            provider = VLLMTextProvider(LocalRuntimeConfig(model_path=str(args.model), max_model_len=4096,
                gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch,
                chat_template_kwargs={"enable_thinking": False}))
            encoded = [provider.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
            if any(len(x) != 1 for x in encoded) or len({x[0] for x in encoded}) != 4:
                raise ValueError("choice letters are not distinct single tokens")
            ids = [x[0] for x in encoded]
            params = provider.SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=ids)
            for number, i in enumerate(pending, 1):
                item = jobs[i]
                results = []
                for start in range(0, len(item["pairs"]), args.batch):
                    ensure_gpu_headroom(args.gpu)
                    pairs = item["pairs"][start:start+args.batch]
                    prompts = [{"prompt_token_ids": native_prompt_ids(provider.tokenizer, x["messages"])} for x in pairs]
                    outputs = provider.llm.generate(prompts, params, use_tqdm=False)
                    if len(outputs) != len(pairs):
                        raise ValueError("incomplete choice logits")
                    for pair, output in zip(pairs, outputs, strict=True):
                        probs = normalized_scores(output.outputs[0].logprobs[0], ids)
                        results.append({"old_index": pair["old_index"], "update_index": pair["update_index"],
                                        "probabilities": probs, "change_probability": probs[0] + probs[1]})
                row = {"item_id": item["item_id"], "jobs_digest": manifest["jobs_digest"],
                       "model_revision": args.model.name, "pairs": results}
                for attempt in range(10000):
                    try:
                        private_create(directory / f"{i:06d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("checkpoint attempts exhausted")
                print(json.dumps({"gpu": args.gpu, "done": len(done) + number,
                                  "total": len(done) + len(pending)}), flush=True)
        finally:
            guard.stop.set(); sharing.done.set()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("build")
    for name in ("source", "screen", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--commit", required=True)
    run = sub.add_parser("infer")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--gpu", choices=("0", "1"), required=True)
    run.add_argument("--batch", type=int, default=64)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    build(args) if args.phase == "build" else infer(args)


if __name__ == "__main__":
    main()
