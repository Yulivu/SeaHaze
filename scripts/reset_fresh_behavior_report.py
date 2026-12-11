#!/usr/bin/env python3
"""Wait for both fresh behavior shards and report only aggregate scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_p11_a_dev import completed_pairs
from seahaze.reset.evaluation import scored_response


def alive(pid, script):
    process = Path("/proc") / str(pid)
    try:
        return ((process / "stat").read_text().split()[2] != "Z"
                and str(script).encode() in (process / "cmdline").read_bytes().split(b"\0"))
    except (OSError, IndexError):
        return False


def aggregate(items, pairs):
    if len(items) != len(pairs):
        raise ValueError("fresh behavior pair coverage incomplete")
    totals = {condition: Counter() for condition in ("none", "latest")}
    for index, item in enumerate(items):
        pair = pairs[index]
        if pair["item_id"] != item["item_id"]:
            raise ValueError("fresh behavior identity mismatch")
        for response in pair["rows"]:
            score = scored_response(item, response)
            label = "changed" if item["operation"] in {"revise", "revoke"} else item["operation"]
            counts = totals[score["condition"]]
            counts[f"{label}_total"] += 1
            counts[f"{label}_correct"] += score["gated_correct"]
            counts["all_total"] += 1
            counts["invalid"] += not score["valid"]
    return {condition: dict(counts) for condition, counts in totals.items()}


def collect(root, shards, *, commit, model_revision):
    manifest = json.loads((shards / "manifest_private.json").read_bytes())
    if manifest.get("stage") != "fresh_behavior_shards" or manifest.get("code_commit") != commit:
        raise ValueError("fresh behavior shard provenance mismatch")
    all_ids, total = set(), {condition: Counter() for condition in ("none", "latest")}
    for gpu in (0, 1):
        raw = (shards / f"gpu{gpu}_items_private.jsonl").read_bytes()
        items = [json.loads(line) for line in raw.splitlines()]
        run = root / f"run_gpu{gpu}"
        info = json.loads((run / "manifest_private.json").read_bytes())
        if (len(items) != manifest["gpu_items"][gpu] or info.get("items") != len(items)
                or info.get("items_digest_private") != hashlib.sha256(raw).hexdigest()
                or info.get("code_commit") != commit or info.get("model_revision") != model_revision
                or info.get("physical_gpu") != str(gpu) or info.get("conditions") != ["none", "latest"]):
            raise ValueError("fresh behavior run provenance mismatch")
        ids = {item["item_id"] for item in items}
        if len(ids) != len(items) or ids & all_ids:
            raise ValueError("fresh behavior shards overlap")
        all_ids.update(ids)
        pairs = completed_pairs(run / "pairs_private", items)
        if set(pairs) != set(range(len(items))):
            raise ValueError("fresh behavior shard incomplete")
        for condition, counts in aggregate(items, pairs).items():
            total[condition].update(counts)
    if len(all_ids) != manifest["items"]:
        raise ValueError("fresh behavior total coverage mismatch")
    return {"stage": "fresh_behavior_report", "code_commit": commit, "items": len(all_ids),
            "conditions": {key: dict(value) for key, value in total.items()},
            "quota_complete": manifest["quota_complete"], "uniqueness_status": "unknown",
            "sample_review_required_for_conclusions": True}


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "shards", "queue", "watch-script"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--model-revision", required=True)
    args = parser.parse_args()
    if args.queue.exists() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("fresh behavior report queue configuration invalid")
    launches = [json.loads((args.root / f"launch_gpu{gpu}_private.json").read_bytes()) for gpu in (0, 1)]
    if any(row.get("stage") != "fresh_behavior_none_latest" or row.get("gpu") != gpu
           or row.get("code_commit") != args.commit for gpu, row in enumerate(launches)):
        raise ValueError("fresh behavior launch provenance mismatch")
    os.umask(0o077)
    args.queue.mkdir(mode=0o700)
    while any(alive(row["pid"], args.watch_script) for row in launches):
        time.sleep(2)
    try:
        result = collect(args.root, args.shards, commit=args.commit, model_revision=args.model_revision)
    except (OSError, ValueError, KeyError, TypeError):
        private_write(args.queue / "summary_private.json", {"stage": "fresh_behavior_report", "status": "incomplete"})
        print(json.dumps({"stage": "fresh_behavior_report", "status": "incomplete"}), flush=True)
        return 1
    private_write(args.queue / "summary_private.json", {**result, "status": "complete"})
    print(json.dumps({**result, "status": "complete"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
