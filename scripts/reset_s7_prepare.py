#!/usr/bin/env python3
"""Prepare the S7 API demo set at 200 items and none/latest jobs."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from seahaze.reset.api import add_latest_instruction


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fill(items, selected, total: int, seed: int):
    result = list(selected)
    seen = {str(item["item_id"]) for item in result}
    grouped = defaultdict(list)
    for item in items:
        if str(item["item_id"]) not in seen:
            grouped[(item["reset_type"], item["operation"])].append(item)
    rng = random.Random(seed)
    cells = sorted(grouped)
    for cell in cells:
        rng.shuffle(grouped[cell])
    offset = 0
    while len(result) < total:
        added = False
        for cell in cells:
            rows = grouped[cell]
            if offset < len(rows) and len(result) < total:
                result.append(rows[offset])
                added = True
        if not added:
            break
        offset += 1
    if len(result) != total:
        raise ValueError(f"needed {total} demo items, found {len(result)}")
    return sorted(result, key=lambda item: str(item["item_id"]))


def run(args) -> int:
    retained = _read_jsonl(args.retained)
    demo = _read_jsonl(args.demo)
    selected = _fill(retained, demo, args.total, args.seed)
    jobs = []
    for item in selected:
        for condition in ("none", "latest"):
            messages = item["messages"]
            if condition == "latest":
                messages = add_latest_instruction(messages)
            jobs.append(
                {
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["operation"],
                    "condition": condition,
                    "messages": messages,
                }
            )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "s7_items_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in selected:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    with (args.out / "s7_jobs_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for job in jobs:
            handle.write(json.dumps(job, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(selected),
        "jobs": len(jobs),
        "filled_from_retained": len(selected) - len(demo),
        "by_operation": dict(Counter(item["operation"] for item in selected)),
        "by_type": dict(Counter(item["reset_type"] for item in selected)),
    }
    (args.out / "s7_prepare_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retained", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
