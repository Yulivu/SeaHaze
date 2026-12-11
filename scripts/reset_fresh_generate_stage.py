#!/usr/bin/env python3
"""Generate fresh pilot updates once; construction and two judges come later."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import threading
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.fresh_batch import prepare_fresh_batch
from seahaze.reset.fresh_generation import generate_fresh_event_results
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def private_write(path, value):
    data = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def prepare(plan_dir, ids_path, table_path, audited_table_path, audit_path):
    ready = json.loads((plan_dir / "READY_private.json").read_bytes())
    plan = json.loads((plan_dir / "plan_private.json").read_bytes())
    raw_ids = ids_path.read_bytes()
    ids = [json.loads(line) for line in raw_ids.splitlines()]
    audit = json.loads(audit_path.read_bytes())
    table_bytes = table_path.read_bytes()
    stage = ready.get("stage")
    if (ids_path.name != "dev3.jsonl" or stage not in {"fresh_pilot_plan_only", "fresh_replacement_plan_only",
                                                       "fresh_full_plan_only"}
            or hashlib.sha256(raw_ids).hexdigest() != ready.get("dev3_id_digest_private")
            or audit.get("passed") is not True or audit.get("issue_count") != 0
            or table_bytes != audited_table_path.read_bytes()):
        raise ValueError("fresh plan or phrase audit provenance failed")
    rows, reserve = plan["assignments"], plan["reserve"]
    legal = {(kind, op) for kind, ops in P7_ALLOWED_OPERATIONS.items() for op in ops}
    cells = Counter((row["reset_type"], row["operation"]) for row in rows)
    sources = [row["source_id"] for row in rows]
    full = stage == "fresh_full_plan_only"
    if (not rows or (stage == "fresh_pilot_plan_only" and len(rows) != 60)
            or (stage in {"fresh_replacement_plan_only", "fresh_full_plan_only"}
                and ready.get("primary_items") != len(rows))
            or (not full and len(set(sources)) != len(rows)) or not set(sources).issubset(ids)
            or len(set(reserve)) != len(reserve) or not set(reserve).issubset(ids)
            or not set(sources).isdisjoint(reserve) or not set(cells).issubset(legal)
            or (stage == "fresh_pilot_plan_only" and (set(cells) != legal or min(cells.values()) < 2))
            or len({row["pilot_index"] for row in rows}) != len(rows)
            or any(type(row["pilot_index"]) is not int or row["pilot_index"] < 0
                   or (not full and row["pilot_index"] >= 60) for row in rows)
            or len({row["event_seed"] for row in rows}) != len(rows)):
        raise ValueError("fresh plan allocation invalid")
    return prepare_fresh_batch(rows, phrase_table=json.loads(table_bytes),
                               index_limit=None if full else 60, allow_source_reuse=full)


def generate_batches(candidates, *, provider, out, seed, batch_size=8):
    """Journal each attempt before inference; failed or interrupted events are not retried."""
    total_events, successful = 0, 0
    for batch_no, start in enumerate(range(0, len(candidates), batch_size)):
        group = candidates[start:start + batch_size]
        events = [event for candidate in group for event in candidate["events"]]
        serialized = [{**candidate, "events": [asdict(event) for event in candidate["events"]]}
                      for candidate in group]
        private_write(out / f"batch_{batch_no:03d}_intent_private.json", {"candidates": serialized})
        results = generate_fresh_event_results(events, provider=provider, seed=seed + batch_no)
        private_write(out / f"batch_{batch_no:03d}_results_private.json", {"event_results": results})
        total_events += len(results)
        successful += sum(result.get("success") is True for result in results.values())
        print(json.dumps({"phase": "fresh_update_generation", "batches_complete": batch_no + 1,
                          "items_attempted": start + len(group), "update_events": total_events,
                          "updates_validated": successful}), flush=True)
    return {"items_attempted": len(candidates), "update_events": total_events, "updates_validated": successful}


class MemoryGuard:
    def __init__(self, gpu):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.device = pynvml.nvmlDeviceGetHandleByIndex(int(gpu))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def memory(self):
        m = self.nvml.nvmlDeviceGetMemoryInfo(self.device)
        return m.free, m.total

    def watch(self):
        while not self.stop.wait(0.25):
            try:
                free, total = self.memory()
                if total > 0 and free / total >= 0.15:
                    continue
            except Exception:
                pass
            os.killpg(os.getpgrp(), signal.SIGTERM)
            return


def main():
    parser = argparse.ArgumentParser()
    for name in ("plan-dir", "ids", "table", "audited-table", "audit", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--memory-utilization", type=float, default=0.32)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (not args.execute or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)
            or "qwen" not in str(args.model).lower() or not args.model.is_dir()
            or len(args.code_commit) != 40 or not 0 < args.memory_utilization <= 0.5):
        raise RuntimeError("fresh generation execution configuration invalid")
    candidates, rejected = prepare(args.plan_dir, args.ids, args.table, args.audited_table, args.audit)
    if not candidates or args.out.exists() or (args.plan_dir / "generation_claim_private.json").exists():
        raise RuntimeError("fresh generation plan is empty, claimed, or output exists")
    guard = MemoryGuard(args.gpu)
    free, total = guard.memory()
    if total <= 0 or free - total * args.memory_utilization < total * 0.20:
        raise RuntimeError("fresh generation GPU allocation exceeds available headroom")
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    private_write(args.out / "manifest_private.json", {"stage": "fresh_update_generation_only",
                  "code_commit": args.code_commit, "model": str(args.model), "gpu": args.gpu,
                  "plan_rejected": rejected, "candidates": len(candidates), "batch_size": 8})
    guard.thread.start()
    provider = VLLMTextProvider(LocalRuntimeConfig(model_path=str(args.model), max_model_len=4096,
                              gpu_memory_utilization=args.memory_utilization, max_num_seqs=32,
                              chat_template_kwargs={"enable_thinking": False}))
    private_write(args.plan_dir / "generation_claim_private.json", {"output_private": str(args.out)})
    summary = generate_batches(candidates, provider=provider, out=args.out, seed=20261212)
    private_write(args.out / "summary_private.json", {"stage": "updates_only", **summary})
    print(json.dumps({"phase": "fresh_update_generation_complete", **summary}), flush=True)
    guard.stop.set()


if __name__ == "__main__":
    main()
