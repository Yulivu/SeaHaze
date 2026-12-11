#!/usr/bin/env python3
"""Audit the two T3 judge runs without silently merging contested items."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_p7_judge_run import completed_judgments
from scripts.reset_p11_a_dev import _private_create
from scripts.reset_t3_replacement_judge import judge_jobs


def audited_judgments(directory, family, jobs):
    config = json.loads((directory / "manifest_private.json").read_text())
    summary = json.loads((directory / "summary_private.json").read_text())
    payload = json.dumps(jobs, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    job_digest = hashlib.sha256(payload).hexdigest()
    if (config.get("stage") != "t3_replacement_judge" or config.get("family") != family
            or not isinstance(config.get("model_revision"), str) or not config["model_revision"]
            or config.get("jobs") != len(jobs) or config.get("jobs_digest_private") != job_digest
            or config.get("template_input") != "native_token_ids" or config.get("thinking") is not False
            or config.get("temperature") != 0 or config.get("max_new_tokens") != 1 or config.get("threshold") != -2.0
            or summary.get("stage") != "t3_judge_complete" or summary.get("family") != family
            or summary.get("items") != len(jobs)):
        raise ValueError("T3 judge provenance mismatch")
    rows = completed_judgments(directory / "rows_private", jobs)
    if len(rows) != len(jobs) or summary.get("yes") != sum(row["score"] > -2 for row in rows.values()):
        raise ValueError("T3 judge coverage mismatch")
    return [rows[i]["score"] > -2 for i in range(len(jobs))]


def run(args):
    resolved, jobs = judge_jobs(args.prepared, args.generation, args.v1, args.v2, args.phrase_table)
    qwen = audited_judgments(args.qwen, "qwen", jobs)
    gemma = audited_judgments(args.gemma, "gemma", jobs)
    decisions = [{"item_id": item["item_id"], "qwen_yes": q, "gemma_yes": g, "judge_pass": q and g}
                 for item, q, g in zip(resolved, qwen, gemma, strict=True)]
    both = sum(row["judge_pass"] for row in decisions)
    summary = {"stage": "t3_replacement_judge_report", "code_commit": args.code_commit,
               "items": len(resolved), "qwen_yes": sum(qwen), "gemma_yes": sum(gemma),
               "both_yes": both, "disagreements": sum(q != g for q, g in zip(qwen, gemma, strict=True)),
               "not_both_yes": len(resolved) - both, "all_two_judge_pass": both == len(resolved),
               "merged": False, "uniqueness_filter_applied": False,
               "external_source_twin_links": sum(item["replacement_external_twin"] for item in resolved)}
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "decisions_private.json", {"items": decisions})
    _private_create(args.out / "summary_private.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "code_commit"}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("v1", "v2", "phrase-table", "prepared", "generation", "qwen", "gemma", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
