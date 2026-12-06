#!/usr/bin/env python3
"""Prepare the Supplement 32 stratified 120-item API check."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.sampling import (
    S1_GROUP_QUOTAS,
    make_s1_jobs,
    s1_token_estimate,
    stratified_sample,
)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _save_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run(args) -> int:
    items = _read_jsonl(args.items)
    selected = stratified_sample(items, group_key="group", quotas=S1_GROUP_QUOTAS, seed=args.seed)
    jobs = make_s1_jobs(selected)
    estimate = s1_token_estimate(jobs)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _save_jsonl(args.out / "s1_items_private.jsonl", selected)
    _save_jsonl(args.out / "s1_jobs_private.jsonl", jobs)
    summary = {
        "seed": args.seed,
        "items": len(selected),
        "jobs": len(jobs),
        "group_counts": {group: sum(item["group"] == group for item in selected) for group in S1_GROUP_QUOTAS},
        "estimated_input_tokens": estimate["estimated_input_tokens"],
        "external_api_called": False,
    }
    (args.out / "s1_prepare_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
