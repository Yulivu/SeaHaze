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
    provider = OpenAICompatibleProvider(ProviderConfig.from_env())
    rows = run_jobs(provider, jobs, max_new_tokens=64)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "s1_api_rows_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "jobs": len(rows),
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
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
