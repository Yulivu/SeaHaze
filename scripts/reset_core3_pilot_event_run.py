#!/usr/bin/env python3
"""Two-family pilot with immutable, individually retried event checkpoints."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import time
from pathlib import Path

from scripts.reset_core3_pilot_run import before, ready_for_pilot, request_publish, smoke, verified_records
from scripts.reset_core3_pilot_worker import gemma_judge, generate_and_judge, plan_digest
from scripts.reset_dev3_retry_worker import atomic_create, event_from_raw
from seahaze.reset.core3_event_gate import event_verdict, revoke_wording_allowed
from seahaze.reset.core3_no_replacement import bind_bundle, build_jobs
from seahaze.reset.fresh_event_retry import MAX_ATTEMPTS, attempt_seed
from seahaze.reset.fresh_judges import build_fresh_judge_jobs
from seahaze.reset.types import Operation


CHANGED = {Operation.REVOKE, Operation.REVISE, Operation.MENTION}


def single(record, index):
    return {**record, "events": [record["events"][index]]}


def attempt_path(root, kind, key, index, attempt):
    return root / kind / f"{key}.{index:02d}.{attempt:02d}.json"


def publish(reclaim, kind, path):
    if reclaim is not None:
        request_publish(reclaim, kind, path.stem, path)


def seed_for(event_id, attempt):
    return attempt_seed(run_seed="core3-pilot-event-v1", source_epoch=0, event_id=event_id, attempt=attempt)


def checked_request(record, index, attempt, value):
    one = single(record, index)
    event = event_from_raw(one["events"][0])
    if (value.get("event_id") != event.setting_id or value.get("attempt") != attempt
            or value.get("parent_sha256") != plan_digest(record)
            or value.get("plan_sha256") != plan_digest(one)
            or value.get("seed") != seed_for(event.setting_id, attempt)
            or value.get("status") not in {"qwen_complete", "generation_rejected", "revoke_wording_rejected"}):
        raise ValueError("event request identity invalid")
    return one, event


def event_state(root, record, key, index, models, *, reclaim=None):
    """Return the first unresolved attempt or accepted checkpoint; no sibling is reset."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request_path = attempt_path(root, "event_requests", key, index, attempt)
        if not request_path.exists():
            return "generate", attempt, None
        publish(reclaim, "event_qwen", request_path)
        request = json.loads(request_path.read_bytes())
        one, event = checked_request(record, index, attempt, request)
        if request["status"] != "qwen_complete":
            continue
        response_path = attempt_path(root, "event_responses", key, index, attempt)
        if not response_path.exists():
            return "waiting", attempt, None
        publish(reclaim, "event_gemma", response_path)
        response = json.loads(response_path.read_bytes())
        if (response.get("parent_sha256") != plan_digest(record) or response.get("attempt") != attempt
                or response.get("event_id") != event.setting_id or response.get("plan_sha256") != plan_digest(one)
                or response.get("status") != "gemma_complete"):
            raise ValueError("event response identity invalid")
        verdict = event_verdict(event, request["results"][event.setting_id], models=models,
                                qwen_change=request["qwen_change"], gemma_change=response["gemma_change"],
                                qwen_replacement=request["qwen_replacement"],
                                gemma_replacement=response["gemma_replacement"])
        if verdict == "accepted":
            return "accepted", attempt, (request, response)
    return "exhausted", MAX_ATTEMPTS, None


def combine(record, accepted, models):
    """Rebind validated singleton votes to the exact complete-item job sets."""
    events = [event_from_raw(raw) for raw in record["events"]]
    results = {event_id: pair[0]["results"][event_id] for event_id, pair in accepted.items()}
    ordinary, replacement = build_fresh_judge_jobs(events, results), build_jobs(events, results)
    output = {}
    for family, position in (("qwen", 0), ("gemma", 1)):
        for kind, jobs in (("change", ordinary), ("replacement", replacement)):
            votes = {}
            for pair in accepted.values():
                bundle = pair[position][f"{family}_{kind}"]
                votes.update(bundle["votes_private"])
            output[f"{family}_{kind}"] = bind_bundle(jobs, {"family": family,
                "model_path_private": models[family], "thinking_disabled": True, "votes_private": votes})
    digest = plan_digest(record)
    return ({"plan_sha256": digest, "status": "qwen_complete", "results": results,
             "qwen_change": output["qwen_change"], "qwen_replacement": output["qwen_replacement"]},
            {"plan_sha256": digest, "status": "gemma_complete", "gemma_change": output["gemma_change"],
             "gemma_replacement": output["gemma_replacement"]})


def qwen_pass(root, records, provider, deadline, models, *, reclaim=None):
    pending = 0
    for key, record in sorted(records.items()):
        final = root / "qwen" / f"{key}.json"
        if final.exists():
            row = json.loads(final.read_bytes())
            if row.get("plan_sha256") != plan_digest(record) or row.get("status") not in {"qwen_complete", "event_retry_exhausted"}:
                raise ValueError("completed item identity invalid")
            if row["status"] == "qwen_complete" and not (root / "gemma" / f"{key}.json").is_file():
                raise ValueError("completed item missing Gemma output")
            publish(reclaim, "qwen", final)
            if row["status"] == "qwen_complete":
                publish(reclaim, "gemma", root / "gemma" / f"{key}.json")
            continue
        accepted, exhausted = {}, []
        for index, raw in enumerate(record["events"]):
            event = event_from_raw(raw)
            if event.operation not in CHANGED:
                continue
            status, attempt, pair = event_state(root, record, key, index, models, reclaim=reclaim)
            if status == "accepted":
                accepted[event.setting_id] = pair
            elif status == "exhausted":
                exhausted.append(event.setting_id)
            elif status == "generate":
                if not before(deadline):
                    return False
                one = single(record, index)
                seed = seed_for(event.setting_id, attempt)
                row = generate_and_judge(one, provider, seed=seed, temperature=0 if attempt == 1 else 0.7,
                                         l0_variant=attempt - 1)
                if row["status"] == "qwen_complete" and not revoke_wording_allowed(event, row["results"][event.setting_id]):
                    row["status"] = "revoke_wording_rejected"
                row.update(event_id=event.setting_id, attempt=attempt, seed=seed, parent_sha256=plan_digest(record))
                path = attempt_path(root, "event_requests", key, index, attempt)
                atomic_create(path, row)
                publish(reclaim, "event_qwen", path)
                pending += 1
            else:
                pending += 1
        if exhausted:
            atomic_create(final, {"plan_sha256": plan_digest(record), "status": "event_retry_exhausted",
                                  "event_ids": exhausted, "max_attempts": MAX_ATTEMPTS})
            publish(reclaim, "qwen", final)
        elif len(accepted) == sum(event_from_raw(x).operation in CHANGED for x in record["events"]):
            qwen, gemma = combine(record, accepted, models)
            gemma_path = root / "gemma" / f"{key}.json"
            atomic_create(gemma_path, gemma)
            atomic_create(final, qwen)
            publish(reclaim, "gemma", gemma_path)
            publish(reclaim, "qwen", final)
            print(json.dumps({"family": "pilot", "item_completed": key}), flush=True)
    if pending == 0 and all((root / "qwen" / f"{key}.json").exists() for key in records):
        atomic_create(root / "qwen_complete.json", {"items": len(records), "complete": True})
        atomic_create(root / "gemma_complete.json", {"items": len(records), "complete": True})
        return True
    return False


def gemma_pass(root, records, provider, deadline, *, reclaim=None):
    count = 0
    for path in sorted((root / "event_requests").glob("*.json")):
        name = path.name[:-5].rsplit(".", 2)
        if len(name) != 3 or name[0] not in records or not name[1].isdigit() or not name[2].isdigit():
            raise ValueError("event request filename invalid")
        key, index, attempt = name[0], int(name[1]), int(name[2])
        record, request = records[key], json.loads(path.read_bytes())
        one, event = checked_request(record, index, attempt, request)
        if request["status"] != "qwen_complete":
            continue
        output = attempt_path(root, "event_responses", key, index, attempt)
        if output.exists():
            publish(reclaim, "event_gemma", output)
            continue
        if not before(deadline):
            break
        result = gemma_judge(one, request, provider, seed=request["seed"])
        result.update(parent_sha256=plan_digest(record), event_id=event.setting_id, attempt=attempt)
        atomic_create(output, result)
        publish(reclaim, "event_gemma", output)
        count += 1
    return count


def execute(args):
    import pynvml
    from scripts.reset_active_rejudge import ExternalUseGuard
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

    deadline = dt.datetime.fromisoformat(args.deadline)
    if (deadline.tzinfo is None or not before(deadline) or not args.execute
            or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or os.getpid() != os.getpgrp()
            or os.getpid() != os.getsid(0) or args.family not in str(args.model).casefold()
            or not args.model.is_dir() or not ready_for_pilot(args.reclaim)):
        raise RuntimeError("pilot model execution or P1 dependency invalid")
    records = verified_records(args.root)
    manifest = json.loads((args.root / "manifest_private.json").read_bytes())
    if str(args.model.resolve()) != manifest["models"][args.family] or deadline != dt.datetime.fromisoformat(manifest["deadline"]):
        raise ValueError("pilot model or deadline differs from frozen manifest")
    for kind in ("event_requests", "event_responses"):
        (args.root / kind).mkdir(mode=0o700, exist_ok=True)
    with (args.root / f"{args.family}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard, sharing = MemoryGuard(args.gpu), ExternalUseGuard(args.gpu, pynvml)
        free, total = guard.memory()
        if total <= 0 or free - total * 0.35 < total * 0.15 or not sharing.safe() or not before(deadline):
            raise RuntimeError("pilot GPU preflight or deadline failed")
        guard.thread.start()
        sharing.thread.start()
        try:
            model = VLLMTextProvider(LocalRuntimeConfig(model_path=str(args.model), max_model_len=4096,
                gpu_memory_utilization=0.35, max_num_seqs=32, chat_template_kwargs={"enable_thinking": False}))
            if not before(deadline):
                return
            smoke(args.family, model)
            atomic_create(args.root / f"{args.family}_smoke.json", {"passed": True, "synthetic": True})
            while before(deadline):
                if args.family == "qwen":
                    if qwen_pass(args.root, records, model, deadline, manifest["models"], reclaim=args.reclaim):
                        return
                else:
                    gemma_pass(args.root, records, model, deadline, reclaim=args.reclaim)
                    if (args.root / "qwen_complete.json").is_file():
                        return
                time.sleep(1)
        finally:
            guard.stop.set()
            sharing.done.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run",))
    for name in ("root", "reclaim", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--family", choices=("qwen", "gemma"), required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--execute", action="store_true")
    os.umask(0o077)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
