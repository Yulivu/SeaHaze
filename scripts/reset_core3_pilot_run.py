#!/usr/bin/env python3
"""Guarded per-item workers for a core3/demo pilot, not a final core build."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import time
from pathlib import Path

from scripts.reset_core3_pilot_worker import gemma_judge, generate_and_judge, plan_digest
from scripts.reset_dev3_retry_worker import atomic_create


def before(deadline):
    return dt.datetime.now(dt.timezone.utc) < deadline


def read_plans(folders, expected=60):
    records = {}
    for split in ("demo", "core3"):
        directory = folders[split]
        summary = json.loads((directory / "summary.json").read_bytes())
        files = sorted((directory / "items").glob("*.json"))
        if (summary.get("stage") != "pilot_event_plans_only" or summary.get("split") != split
                or summary.get("planned") != expected or len(files) != expected
                or [p.name for p in files] != [f"{i:03d}.json" for i in range(expected)]):
            raise ValueError("pilot item-plan coverage invalid")
        for index, path in enumerate(files):
            row = json.loads(path.read_bytes())
            if row["assignment"]["pilot_index"] != index:
                raise ValueError("pilot item-plan index invalid")
            records[f"{split}-{index:03d}"] = row
    event_ids = [event["setting_id"] for row in records.values() for event in row.get("events", [])]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("pilot event IDs overlap")
    return records


def init(root, folders, *, models, commit, deadline, expected=60):
    if deadline.tzinfo is None or not before(deadline):
        raise ValueError("pilot deadline must be future and timezone-aware")
    if (root.exists() or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or set(models) != {"qwen", "gemma"} or models["qwen"] == models["gemma"]
            or any(family not in str(path).casefold() or not path.is_dir() for family, path in models.items())):
        raise ValueError("pilot run output or commit invalid")
    records = read_plans(folders, expected=expected)
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name in ("qwen", "gemma"):
        (root / name).mkdir(mode=0o700)
    manifest = {"stage": "pilot_runtime_prepared_not_queued", "commit": commit,
                "folders": {key: str(value) for key, value in folders.items()}, "expected_per_split": expected,
                "deadline": deadline.isoformat(),
                "models": {key: str(value.resolve()) for key, value in models.items()},
                "plan_digests": {key: plan_digest(value) for key, value in records.items()}}
    atomic_create(root / "manifest_private.json", manifest)
    return {"planned": len(records), "stage": manifest["stage"]}


def verified_records(root):
    manifest = json.loads((root / "manifest_private.json").read_bytes())
    if manifest.get("stage") != "pilot_runtime_prepared_not_queued":
        raise ValueError("pilot runtime manifest invalid")
    folders = {key: Path(value) for key, value in manifest["folders"].items()}
    records = read_plans(folders, expected=manifest["expected_per_split"])
    if {key: plan_digest(value) for key, value in records.items()} != manifest["plan_digests"]:
        raise ValueError("pilot event plan changed")
    return records


def request_publish(reclaim, family, key, checkpoint):
    if reclaim is not None:
        atomic_create(reclaim / f"publish_request_pilot_{family}_{key}.json", {"paths": [str(checkpoint)]})


def done_qwen(root, records, provider, deadline, *, reclaim=None):
    for index, (key, record) in enumerate(sorted(records.items())):
        checkpoint = root / "qwen" / f"{key}.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_bytes())
            if (saved.get("plan_sha256") != plan_digest(record)
                    or saved.get("status") not in {"qwen_complete", "generation_rejected", "plan_rejected"}):
                raise ValueError("Qwen checkpoint identity invalid")
            request_publish(reclaim, "qwen", key, checkpoint)
            continue
        if not before(deadline):
            return False
        result = generate_and_judge(record, provider, seed=20261212 + index)
        atomic_create(checkpoint, result)
        request_publish(reclaim, "qwen", key, checkpoint)
        print(json.dumps({"family": "qwen", "completed": index + 1, "items": len(records)}), flush=True)
    atomic_create(root / "qwen_complete.json", {"items": len(records), "complete": True})
    return True


def gemma_pending(root, records, provider, deadline, *, reclaim=None):
    processed = 0
    for index, (key, record) in enumerate(sorted(records.items())):
        request_path, output = root / "qwen" / f"{key}.json", root / "gemma" / f"{key}.json"
        if not request_path.exists():
            continue
        request = json.loads(request_path.read_bytes())
        if request.get("plan_sha256") != plan_digest(record):
            raise ValueError("Qwen request identity invalid")
        if request.get("status") in {"generation_rejected", "plan_rejected"}:
            continue
        if request.get("status") != "qwen_complete":
            raise ValueError("Qwen request status invalid")
        if output.exists():
            saved = json.loads(output.read_bytes())
            if saved.get("plan_sha256") != plan_digest(record) or saved.get("status") != "gemma_complete":
                raise ValueError("Gemma checkpoint identity invalid")
            request_publish(reclaim, "gemma", key, output)
            continue
        if not before(deadline):
            return processed
        result = gemma_judge(record, request, provider, seed=20261222 + index)
        atomic_create(output, result)
        request_publish(reclaim, "gemma", key, output)
        processed += 1
        print(json.dumps({"family": "gemma", "new_completed": processed}), flush=True)
    return processed


def ready_for_pilot(root):
    try:
        return (all(json.loads((root / f"selected_worker_gpu{gpu}/judge_complete.json").read_bytes())
                    .get("complete") is True for gpu in (0, 1))
                and (root / "selected_result/RESULT_SELECTED.md").is_file()
                and json.loads((root / "publish_request_selected_report.result.json").read_bytes())
                .get("ok") is True)
    except (OSError, ValueError, TypeError):
        return False


def smoke(family, provider):
    from dataclasses import asdict

    from seahaze.reset.construction import EventPlan
    from seahaze.reset.fresh_generation import generate_fresh_event_results
    from seahaze.reset.types import Ambiguity, Operation, ResetType

    event = EventPlan(setting_id="pilot-synthetic", reset_type=ResetType.T2, operation=Operation.REVOKE,
                      ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                      setting_text="Call me Rowan.", old_value="Rowan", new_value=None,
                      metadata={"l0_update_text": "Stop using that name."})
    record = {"status": "event_plan_only", "assignment": {"pilot_index": 0},
              "events": [asdict(event)], "probe": "Hello?"}
    if family == "qwen":
        result = generate_and_judge(record, provider, seed=20261212)
        bundles = (result.get("qwen_change"), result.get("qwen_replacement"))
    else:
        results = generate_fresh_event_results([event], seed=20261212)
        request = {"plan_sha256": plan_digest(record), "status": "qwen_complete", "results": results}
        result = gemma_judge(record, request, provider, seed=20261212)
        bundles = (result.get("gemma_change"), result.get("gemma_replacement"))
    if any(not isinstance(bundle, dict) or type(bundle["votes_private"].get("pilot-synthetic")) is not bool
           for bundle in bundles):
        raise RuntimeError("pilot synthetic judge smoke failed")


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
    if (str(args.model.resolve()) != manifest["models"][args.family]
            or deadline != dt.datetime.fromisoformat(manifest["deadline"])):
        raise ValueError("pilot model or deadline differs from frozen manifest")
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
            if args.family == "qwen":
                done_qwen(args.root, records, model, deadline, reclaim=args.reclaim)
            else:
                while before(deadline):
                    gemma_pending(args.root, records, model, deadline, reclaim=args.reclaim)
                    if (args.root / "qwen_complete.json").exists():
                        needed = [key for key in records if json.loads((args.root / "qwen" / f"{key}.json").read_bytes())
                                  .get("status") == "qwen_complete"]
                        if all((args.root / "gemma" / f"{key}.json").is_file() for key in needed):
                            atomic_create(args.root / "gemma_complete.json", {"items_judged": len(needed), "complete": True})
                            return
                    time.sleep(1)
        finally:
            guard.stop.set()
            sharing.done.set()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("init")
    for name in ("root", "demo", "core3", "qwen", "gemma"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--commit", required=True)
    prep.add_argument("--deadline", required=True)
    work = sub.add_parser("run")
    for name in ("root", "reclaim", "model"):
        work.add_argument(f"--{name}", type=Path, required=True)
    work.add_argument("--family", choices=("qwen", "gemma"), required=True)
    work.add_argument("--gpu", choices=("0", "1"), required=True)
    work.add_argument("--deadline", required=True)
    work.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "init":
        print(json.dumps(init(args.root, {"demo": args.demo, "core3": args.core3},
                              models={"qwen": args.qwen, "gemma": args.gemma}, commit=args.commit,
                              deadline=dt.datetime.fromisoformat(args.deadline))))
    else:
        execute(args)


if __name__ == "__main__":
    main()
