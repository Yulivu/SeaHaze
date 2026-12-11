#!/usr/bin/env python3
"""Resumable fresh-event regeneration and two local judges on assigned GPUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from collections import Counter
from pathlib import Path

from scripts.reset_dev3_retry_journal import append, latest
from scripts.reset_fresh_behavior_shards import preflight
from scripts.reset_fresh_full_accept import replies_valid, to_item
from scripts.reset_fresh_generate_stage import MemoryGuard
from scripts.reset_fresh_strict_source_gate import exact_template
from seahaze.reset.api import add_latest_instruction
from seahaze.reset.construction import EventPlan
from seahaze.reset.design import p7_design_valid
from seahaze.reset.fresh_assembly import assemble_fresh_history
from seahaze.reset.fresh_event_retry import attempt_seed, next_action, record_generation, record_vote, replace_source
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.fresh_judges import build_fresh_judge_jobs, generate_fresh_judge_votes
from seahaze.reset.fresh_source import load_fresh_dev3_sources
from seahaze.reset.fresh_template import render_checked_fresh_prompt
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.revision_values import revision_value_status
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


def atomic_create_bytes(path, data):
    """Publish a complete new file without overwriting a previous artifact."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("retry artifact differs from existing file")
        return
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("retry artifact concurrent mismatch") from None
    finally:
        if temp.exists():
            temp.unlink()


def atomic_create(path, value):
    data = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    atomic_create_bytes(path, data)


def event_from_raw(raw):
    return EventPlan(**{**raw, "reset_type": ResetType(raw["reset_type"]),
                        "operation": Operation(raw["operation"]), "ambiguity": Ambiguity(raw["ambiguity"])})


def artifact_key(number, event_id, entry):
    digest = hashlib.sha256(event_id.encode()).hexdigest()[:20]
    return f"{number:06d}.{digest}.{entry['source_epoch']:04d}.{entry['attempts']:02d}.json"


def judge_jobs(event, entry):
    return build_fresh_judge_jobs([event], {event.setting_id: entry["result"]})


def checked_item(candidate, state, source, tokenizers):
    events = [event_from_raw(raw) for raw in candidate["events"]]
    results = {key: entry["result"] for key, entry in state["events"].items()}
    args = {"source_messages": source, "events": events, "event_results": results, "probe": candidate["probe"]}
    assembled = assemble_fresh_history(**args)
    for tokenizer in tokenizers.values():
        render_checked_fresh_prompt(tokenizer=tokenizer, assembled=assembled, **args)
        if not all(exact_template(tokenizer, messages)
                   for messages in (assembled["messages"], add_latest_instruction(assembled["messages"]))):
            raise ValueError("actual behavior template differs")
    assignment = {**candidate["assignment"], "source_id": state["source_id"]}
    # The serialized events contain plain strings.  asdict(EventPlan) retains
    # Enum instances, and downstream design checks intentionally use str().
    row = {"assignment": assignment, "events": candidate["events"], "assembled": assembled}
    if not replies_valid(row):
        raise ValueError("reply or truth check failed")
    item = to_item(row)
    require_resolved_histories([item])
    if not p7_design_valid(item) or revision_value_status(item) not in {"not_applicable", "different"}:
        raise ValueError("design check failed")
    preflight([item], tokenizers["qwen"], 32768, 64)
    return item


def next_source(snapshot, sources):
    return next((source for source in sources if source not in snapshot["tried_sources"]), None)


def advance(snapshot, candidate, number, *, qwen, root, sources, tokenizers, gemma_model):
    """Perform at most one durable candidate transition, returning new state."""
    if snapshot["status"] != "active":
        return snapshot
    state = snapshot["state"]
    action = next_action(state)
    if action["action"] == "complete":
        try:
            item = checked_item(candidate, state, sources[state["source_id"]], tokenizers)
        except (ValueError, KeyError, TypeError):
            source = next_source(snapshot, sources)
            if source is None:
                return {**snapshot, "status": "source_exhausted"}
            state = {**state, "source_id": source, "source_epoch": state["source_epoch"] + 1}
            return {**snapshot, "state": state, "tried_sources": [*snapshot["tried_sources"], source]}
        atomic_create(root / "items" / f"{number:06d}.json", item)
        return {**snapshot, "status": "accepted"}
    event_id = action["event_id"]
    entry = state["events"][event_id]
    event = event_from_raw(next(raw for raw in candidate["events"] if raw["setting_id"] == event_id))
    if action["action"] == "replace_source":
        source = next_source(snapshot, sources)
        if source is None:
            return {**snapshot, "status": "source_exhausted"}
        state = replace_source(state, event_id, source)
        return {**snapshot, "state": state, "tried_sources": [*snapshot["tried_sources"], source]}
    if action["action"] == "generate":
        seed = attempt_seed(run_seed="dev3-event-retry-v1", source_epoch=entry["source_epoch"],
                            event_id=event_id, attempt=action["attempt"])
        result = generate_fresh_event_results([event], provider=qwen, seed=seed, temperature=0.7,
                                             l0_variant=action["attempt"])[event_id]
        state = record_generation(state, event_id, result)
        state["events"][event_id]["seed"] = seed
        return {**snapshot, "state": state}
    jobs = judge_jobs(event, entry)
    if action["family"] == "qwen":
        bundle = generate_fresh_judge_votes(qwen, jobs, family="qwen", seed=20261220 + entry["attempts"])
        return {**snapshot, "state": record_vote(state, event_id, "qwen", bundle["votes_private"][event_id])}
    key = artifact_key(number, event_id, entry)
    request = {"job": jobs[0], "family": "gemma", "key": key}
    atomic_create(root / "requests" / key, request)
    vote_path = root / "votes" / key
    if not vote_path.exists():
        return snapshot
    vote = json.loads(vote_path.read_bytes())
    if (vote.get("key") != key or vote.get("family") != "gemma" or vote.get("event_id") != event_id
            or vote.get("model_path_private") != str(gemma_model)):
        raise ValueError("Gemma vote provenance mismatch")
    return {**snapshot, "state": record_vote(state, event_id, "gemma", vote.get("vote"))}


def check_execution(args):
    if (os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)
            or args.family not in str(args.model).casefold() or not args.model.is_dir()):
        raise RuntimeError("retry worker needs its own authorized GPU session")
    guard = MemoryGuard(args.gpu)
    free, total = guard.memory()
    if total <= 0 or free - total * args.memory_utilization < total * 0.15:
        raise RuntimeError("retry worker lacks GPU headroom")
    guard.thread.start()
    return guard


def provider(args):
    return VLLMTextProvider(LocalRuntimeConfig(model_path=str(args.model), max_model_len=4096,
                            gpu_memory_utilization=args.memory_utilization, max_num_seqs=32,
                            chat_template_kwargs={"enable_thinking": False}))


def run_gemma(args):
    guard = check_execution(args)
    try:
        model = provider(args)
        while not (args.root / "qwen_complete.json").exists():
            pending = [path for path in sorted((args.root / "requests").glob("*.json"))
                       if not (args.root / "votes" / path.name).exists()]
            if not pending:
                time.sleep(1)
                continue
            for start in range(0, len(pending), 16):
                requests = [json.loads(path.read_bytes()) for path in pending[start:start + 16]]
                jobs = [request["job"] for request in requests]
                if len({job["item_id"] for job in jobs}) != len(jobs):
                    requests, jobs = requests[:1], jobs[:1]
                bundle = generate_fresh_judge_votes(model, jobs, family="gemma", seed=20261222)
                votes = bundle["votes_private"]
                for request in requests:
                    event_id = request["job"]["item_id"]
                    atomic_create(args.root / "votes" / request["key"], {"key": request["key"],
                                  "family": "gemma", "event_id": event_id, "vote": votes[event_id],
                                  "model_path_private": bundle["model_path_private"]})
    finally:
        guard.stop.set()


def run_qwen(args):
    from transformers import AutoTokenizer

    manifest = json.loads((args.root / "manifest_private.json").read_bytes())
    sources, _ = load_fresh_dev3_sources(source_path=args.source, id_path=args.ids,
                                         selected_ids=manifest["source_ids_private"])
    if not sources:
        raise ValueError("no valid fresh sources")
    tokenizers = {family: AutoTokenizer.from_pretrained(str(path), local_files_only=True)
                  for family, path in (("qwen", args.model), ("gemma", args.gemma_model))}
    folders = sorted((args.root / "candidates").iterdir())
    if len(folders) != manifest["candidates"]:
        raise ValueError("retry candidate coverage mismatch")
    guard = check_execution(args)
    try:
        model = provider(args)
        while True:
            active = 0
            for folder in folders:
                snapshot = latest(folder / "journal")
                if snapshot["status"] != "active":
                    continue
                active += 1
                candidate = json.loads((folder / "candidate_private.json").read_bytes())
                updated = advance(snapshot, candidate, int(folder.name), qwen=model, root=args.root,
                                  sources=sources, tokenizers=tokenizers, gemma_model=args.gemma_model)
                if updated != snapshot:
                    append(folder / "journal", updated)
            if not active:
                break
            time.sleep(1)
        raw = (Path(manifest["accepted_input_private"]) / "items_private.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["input_digest_private"]:
            raise ValueError("accepted input changed")
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
        items.extend(json.loads(path.read_bytes()) for path in sorted((args.root / "items").glob("*.json")))
        if len({row["item_id"] for row in items}) != len(items):
            raise ValueError("duplicate completed items")
        cells = Counter(f"{item['reset_type']}:{item['operation']}" for item in items)
        shortfall = {cell: max(0, target - cells[cell]) for cell, target in manifest["cell_targets"].items()}
        data = "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in items)
        atomic_create_bytes(args.root / "items_private.jsonl", data.encode())
        result = {"stage": "fresh_full_automatic_checks", "accepted": len(items),
                  "added": len(items) - manifest["accepted_items"], "quota_complete": not any(shortfall.values()),
                  "cell_targets": manifest["cell_targets"], "cell_shortfalls": shortfall,
                  "uniqueness_status": "unknown", "code_commit": args.code_commit or manifest["code_commit"],
                  "initial_retry_code_commit": manifest["code_commit"]}
        atomic_create(args.root / "summary_private.json", result)
        atomic_create(args.root / "qwen_complete.json", {"complete": True})
        print(json.dumps(result), flush=True)
    finally:
        guard.stop.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    for name in ("root", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source", "ids", "gemma-model"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--memory-utilization", type=float, default=0.35)
    parser.add_argument("--code-commit")
    args = parser.parse_args()
    if not 0 < args.memory_utilization <= 0.5:
        parser.error("invalid memory utilization")
    if args.family == "qwen" and any(value is None for value in (args.source, args.ids, args.gemma_model)):
        parser.error("qwen worker needs source, ids, and gemma-model")
    os.umask(0o077)
    (run_qwen if args.family == "qwen" else run_gemma)(args)


if __name__ == "__main__":
    main()
