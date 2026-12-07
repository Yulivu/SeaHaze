#!/usr/bin/env python3
"""Run prepared ReSet API jobs with explicit external-call protection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.api import OpenAICompatibleProvider, ProviderConfig, read_jobs, run_jobs


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing external API run without --execute")
    if os.environ.get("RESET_API_ALLOW_EXTERNAL") != "1":
        raise RuntimeError("set RESET_API_ALLOW_EXTERNAL=1 to permit external API calls")
    jobs = read_jobs(args.jobs)
    if args.smoke_one_item:
        if not jobs:
            raise ValueError("jobs file is empty")
        base_id = jobs[0]["base_id"]
        jobs = [job for job in jobs if job["base_id"] == base_id]
        if {job["condition"] for job in jobs} != {"none", "latest"}:
            raise ValueError("smoke run requires one item with none and latest")
    if args.cc_switch_provider:
        config = ProviderConfig.from_cc_switch(
            model=args.model,
            provider_name=args.cc_switch_provider,
            database=args.cc_switch_db,
        )
    else:
        config = ProviderConfig.from_env()
    provider = OpenAICompatibleProvider(config)
    rows = run_jobs(provider, jobs, max_new_tokens=64)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "s1_api_rows_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "jobs": len(rows),
        "smoke_one_item": args.smoke_one_item,
        "temperature": config.temperature,
        "max_tokens_field": config.max_tokens_field,
        "reasoning_effort": config.reasoning_effort,
        "status_counts": {},
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
    }
    for row in rows:
        status = row["status"]
        summary["status_counts"][status] = summary["status_counts"].get(status, 0) + 1
    (args.out / "s1_api_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-one-item", action="store_true")
    parser.add_argument("--cc-switch-provider")
    parser.add_argument("--cc-switch-db", type=Path)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
