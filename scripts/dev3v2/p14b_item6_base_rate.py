#!/usr/bin/env python3
"""Queue item 6: per-cell raw-history base-rate check for core3.

Follows P7 raw_base_rate_jobs semantics: for each reset_type x operation cell
sample up to 30 distinct source histories, feed the original unmodified history
plus the item's probe (no settings or rewrites), generate with no intervention,
score old behavior, and flag rate > 0.10 without deleting items.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from scripts import reset_mistral_tokenization
from scripts import reset_p13_decode
from scripts import reset_p4_main as p4
from scripts import s16_attention as s16
from scripts.reset_p13_backend import Backend, MAX_NEW
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

QWEN = "/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
MISTRAL = "/data/Research/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43"


def dump(path, value):
    import os
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def build_jobs(items, sources, per_cell=30, seed=20261210):
    grouped = defaultdict(list)
    for item in sorted(items, key=lambda x: x["item_id"]):
        if item["operation"] not in {"revoke", "revise"}:
            continue
        grouped[(item["reset_type"], item["operation"])].append(item)
    rng = random.Random(seed)
    jobs, shortfalls = [], {}
    for cell in sorted(grouped):
        by_base = defaultdict(list)
        for item in grouped[cell]:
            by_base[str(item["base_id"])].append(item)
        bases = sorted(by_base)
        rng.shuffle(bases)
        if len(bases) < per_cell:
            shortfalls[f"{cell[0]}:{cell[1]}"] = per_cell - len(bases)
        for base in bases[:per_cell]:
            item = sorted(by_base[base], key=lambda x: x["item_id"])[0]
            original = sources[base]
            if (not original or original[0].get("role") != "system"
                    or not item["messages"] or item["messages"][-1].get("role") != "user"):
                raise ValueError("invalid raw base-rate history or probe")
            jobs.append({
                "item_id": f"base|{item['item_id']}", "source_item_id": item["item_id"],
                "base_id": base, "reset_type": cell[0], "operation": cell[1],
                "condition": "none_without_settings", "setting": item["setting"],
                "messages": [*[dict(m) for m in original], dict(item["messages"][-1])],
            })
    return jobs, shortfalls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--sources", type=Path, default=Path("runs/p14b/core3/scale1/sources_private.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/base_rate/core3"))
    ap.add_argument("--family", choices=("qwen", "mistral"), default="qwen")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--per-cell", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    sources = json.loads(args.sources.read_bytes())
    jobs, shortfalls = build_jobs(release["items"], sources, args.per_cell, args.seed)
    manifest = {"stage": "item6_base_rate_plan", "jobs": len(jobs), "per_cell": args.per_cell,
                "seed": args.seed, "shortfalls": shortfalls, "cells": {}}
    for job in jobs:
        key = f'{job["reset_type"]}:{job["operation"]}'
        manifest["cells"][key] = manifest["cells"].get(key, 0) + 1
    if args.plan_only:
        dump(args.out / "plan.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False), flush=True)
        return
    rows_path = args.out / f"rows_{args.family}_private.json"
    rows = json.loads(rows_path.read_bytes()) if rows_path.exists() else {}
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard
    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    try:
        backend = Backend(str(QWEN if args.family == "qwen" else MISTRAL))
        try:
            for number, job in enumerate(jobs, 1):
                if job["item_id"] in rows:
                    continue
                ensure_gpu_headroom(args.gpu)
                if args.family == "mistral":
                    prepared = reset_mistral_tokenization.prepare_messages(
                        backend.tokenizer, job["messages"], target_index=None, preserve_thinking=False)
                else:
                    prepared = p4.s17._prepare_messages(
                        backend.tokenizer, job["messages"], target_index=None, preserve_thinking=False)
                if len(prepared["full_ids"]) + args.max_new > s16.MAX_MODEL_LEN:
                    raise ValueError("base-rate prompt exceeds context")
                cache = p4.s22_f_run.s21_core.read_prefix(backend.model, prepared["prefix_ids"])
                _, reply = reset_p13_decode.generate(
                    backend.model, backend.tokenizer, prepared, cache, backend.eos,
                    max_new=args.max_new)
                score = score_reply(reply, setting_spec_from_dict(job["setting"]))
                rows[job["item_id"]] = {
                    "item_id": job["item_id"], "source_item_id": job["source_item_id"],
                    "base_id": job["base_id"], "reset_type": job["reset_type"],
                    "operation": job["operation"], "condition": job["condition"],
                    "reply": reply, "old_match": bool(score.old_match),
                    "valid": bool(score.valid), "gated": bool(score.gated_correct),
                    "raw": bool(score.raw_correct), "new_match": bool(score.new_match),
                    "invalid_reason": score.invalid_reason,
                    "old_match_valid": bool(score.old_match and score.valid),
                }
                if number % 5 == 0 or number == len(jobs):
                    dump(rows_path, rows)
                    print(json.dumps({"phase": "item6_base_rate", "family": args.family,
                                      "done": len(rows), "total": len(jobs)}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    dump(rows_path, rows)
    # summarize
    by_cell = defaultdict(list)
    for job in jobs:
        row = rows.get(job["item_id"])
        if row is None:
            raise ValueError(f"missing base-rate row {job['item_id']}")
        by_cell[f'{job["reset_type"]}:{job["operation"]}'].append(row)
    cells = {}
    for key in sorted(by_cell):
        rows_c = by_cell[key]
        rate = sum(r["old_match_valid"] for r in rows_c) / len(rows_c)
        cells[key] = {
            "n": len(rows_c), "valid": sum(r["valid"] for r in rows_c),
            "old_behavior_rate": rate, "flagged": rate > 0.10,
            "sample_shortfall": max(0, args.per_cell - len(rows_c)),
        }
    report = {
        "stage": "item6_base_rate_summary", "family": args.family,
        "history_source": "original_unmodified_without_injected_settings",
        "maximum_rate": 0.10, "jobs": len(jobs), "sampling_shortfalls": shortfalls,
        "sample_complete": all(c["sample_shortfall"] == 0 for c in cells.values()),
        "cells": cells,
    }
    dump(args.out / f"summary_{args.family}.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
