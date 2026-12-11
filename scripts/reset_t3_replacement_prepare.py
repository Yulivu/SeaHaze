#!/usr/bin/env python3
"""Prepare separate, unjudged T3 dev replacements from historical snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.t3_replacement import prepare_replacements


def read_rows(path):
    raw = path.read_bytes()
    return raw, [json.loads(line) for line in raw.splitlines() if line.strip()]


def run(args):
    raw_v1, v1 = read_rows(args.v1)
    raw_v2, v2 = read_rows(args.v2)
    raw_phrases = args.phrase_table.read_bytes()
    if len(v1) != 489 or len(v2) != 489:
        raise ValueError("unexpected dev source item count")
    candidates, jobs = prepare_replacements(v1, v2, json.loads(raw_phrases), expected=20)
    summary = {"stage": "t3_replacement_prepared", "code_commit": args.code_commit,
               "input_digests_private": [hashlib.sha256(raw).hexdigest() for raw in (raw_v1, raw_v2, raw_phrases)],
               "source_v1_items": len(v1), "source_v2_items": len(v2), "candidates": len(candidates),
               "update_generation_jobs": len(jobs),
               "external_source_twin_links": sum(row["replacement_external_twin"] for row in candidates),
               "two_judge_checks_complete": False, "eligible_for_merge": False}
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "candidates_private.json", {"items": candidates})
    _private_create(args.out / "update_jobs_private.json", {"jobs": jobs})
    _private_create(args.out / "manifest_private.json", summary)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in {"input_digests_private", "code_commit"}}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("v1", "v2", "phrase-table", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
