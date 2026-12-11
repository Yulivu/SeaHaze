#!/usr/bin/env python3
"""Revalidate P7 two-judge and raw-history checks; preserve every core item."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts.reset_p7_base_rate_run import completed_base_rates
from scripts.reset_p7_core_build import file_digest
from scripts.reset_p7_core_finalize import read_rows, verify_generated
from scripts.reset_p7_generate_updates import validate_candidate_summary
from scripts.reset_p7_judge_run import completed_judgments, validate_prejudge
from scripts.reset_p11_a_dev import _private_create
from scripts.reset_p12_unique import completed as completed_p12
from scripts.reset_p12_unique import load_run as load_p12_run
from seahaze.reset.core_p7_checks import (
    JUDGE_PROMPT_FORMAT,
    aggregate_judges,
    combine_check_masks,
    judge_jobs,
    p12_history_masks,
    raw_base_rate_jobs,
    summarize_raw_base_rates,
)
from seahaze.reset.core_p7_ids import read_id_manifest, verify_f2_split
from seahaze.reset.core_p7_source import recover_sources
from seahaze.reset.p12_gate import require_three_passing_selfchecks
from seahaze.reset.p12_unique import FAMILIES, build_p7_event_jobs, summarize


def read_judge(directory, family, jobs, expected_digests):
    manifest = json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary_private.json").read_text(encoding="utf-8"))
    if (manifest.get("family") != family or family not in str(manifest.get("model_revision", "")).lower()
            or manifest.get("judge_prompt_format") != JUDGE_PROMPT_FORMAT
            or manifest.get("input_digests_private") != expected_digests or manifest.get("events") != len(jobs)
            or manifest.get("thinking") is not False or manifest.get("temperature") != 0
            or manifest.get("max_new_tokens") != 1 or manifest.get("backend") != "vllm"
            or manifest.get("batch_items") != 1 or summary != {"stage": "p7_judge", "family": family,
                                                                "events": len(jobs), "complete": True}):
        raise ValueError("P7 judge protocol or provenance mismatch")
    rows = completed_judgments(directory / "rows_private", jobs)
    if len(rows) != len(jobs):
        raise ValueError("P7 judge rows incomplete")
    return [rows[index] for index in range(len(jobs))]


def read_p12_core(directory, resolved, original_jobs, expected_digests):
    manifest, jobs = load_p12_run(directory)
    if manifest.get("scope") != "p7_resolved_candidates" or manifest.get("input_digests_private") != expected_digests:
        raise ValueError("P12 new-core input provenance mismatch")
    rebuilt, event_ids = build_p7_event_jobs(resolved)
    saved_mapping = json.loads((directory / "item_mapping_private.json").read_text(encoding="utf-8"))
    expected_mapping = {"events": [{"history_id": key[0], "setting_id": key[1], "job_id": value}
                                   for key, value in sorted(event_ids.items())]}
    if rebuilt != jobs or saved_mapping != expected_mapping:
        raise ValueError("P12 new-core jobs do not match resolved candidates")
    audit = json.loads((directory / "selfcheck_audit.json").read_text(encoding="utf-8"))
    if audit.get("complete") is not True or audit.get("reviewed") is not True:
        raise ValueError("P12 new-core self-check missing")
    votes = {}
    for family in FAMILIES:
        info = json.loads((directory / family / "manifest_private.json").read_text(encoding="utf-8"))
        if (info.get("family") != family or info.get("backend") != "vllm" or info.get("thinking") is not False
                or info.get("temperature") != 0 or info.get("max_new_tokens") != 64
                or info.get("template_input") != "native_token_ids"
                or info.get("jobs_digest_private") != manifest["jobs_digest_private"]):
            raise ValueError("P12 new-core judge protocol mismatch")
        rows = completed_p12(directory / family / "rows_private", jobs, family)
        if set(rows) != set(range(len(jobs))):
            raise ValueError("P12 new-core judge coverage incomplete")
        votes[family] = {jobs[index]["item_id"]: row["vote"] for index, row in rows.items()}
    decisions, report = summarize(jobs, votes)
    if set(event_ids) != {tuple(job["event_key_private"]) for job in original_jobs}:
        raise ValueError("P12 new-core events do not cover P7 judge events")
    return {key: decisions[job_id] for key, job_id in event_ids.items()}, report


def run(args):
    paths = [args.sealed_ids, args.reserved_ids, args.dev_ids]
    if len({(path.stat().st_dev, path.stat().st_ino) for path in paths}) != 3:
        raise ValueError("independent identifier manifests must be distinct files")
    sealed, reserved_list, dev_list = [read_id_manifest(path) for path in paths]
    active, reserved = verify_f2_split(sealed, reserved_list, dev_list, seed=args.f2_seed)
    items = read_rows(args.items)
    validate_candidate_summary(args.items, args.candidate_summary, len(items))
    resolved, update_summary, _ = verify_generated(args.items, items, args.update_dir)
    core = validate_prejudge(args.core_dir, resolved)
    jobs, all_item_events = judge_jobs(resolved)
    expected = [file_digest(path) for path in (args.items, args.candidate_summary,
                                               args.update_dir / "summary_private.json",
                                               args.core_dir / "summary_private.json")]
    qwen = read_judge(args.qwen_judge_dir, "qwen", jobs, expected)
    gemma = read_judge(args.gemma_judge_dir, "gemma", jobs, expected)
    core_mapping = {str(item["item_id"]): all_item_events[str(item["item_id"])] for item in core}
    decisions, judge_report = aggregate_judges(core, jobs, core_mapping, qwen, gemma)
    without_uniqueness = getattr(args, "without_uniqueness", False)
    if without_uniqueness:
        if args.p12_core_dir is not None or args.p12_report is not None:
            raise ValueError("P7 uniqueness modes cannot be mixed")
        candidate_summary = json.loads(args.candidate_summary.read_text(encoding="utf-8"))
        if candidate_summary.get("uniqueness_mode") != "not_applied":
            raise ValueError("P7 candidate uniqueness mode mismatch")
        unique_results, unique_report = None, {"applied": False}
    else:
        if args.p12_core_dir is None or args.p12_report is None:
            raise ValueError("P7 gated mode requires P12 evidence")
        require_three_passing_selfchecks(json.loads(args.p12_report.read_text(encoding="utf-8")))
        event_unique, unique_report = read_p12_core(args.p12_core_dir, resolved, jobs,
                                                    [*expected, file_digest(args.p12_report)])
        unique_results = p12_history_masks(core, core_mapping, event_unique)
    base_manifest = json.loads((args.base_dir / "manifest_private.json").read_text(encoding="utf-8"))
    base_summary = json.loads((args.base_dir / "summary_private.json").read_text(encoding="utf-8"))
    base_expected = [*expected, file_digest(args.f2_candidates), *(file_digest(path) for path in paths)]
    if (base_manifest.get("input_digests_private") != base_expected or base_manifest.get("f2_seed") != args.f2_seed
            or "qwen" not in str(base_manifest.get("model_revision", "")).lower()
            or base_manifest.get("per_cell") != 30 or base_manifest.get("thinking") is not False
            or base_manifest.get("temperature") != 0 or base_manifest.get("max_new_tokens") != 64
            or base_manifest.get("backend") != "vllm" or base_manifest.get("batch_items") != 1):
        raise ValueError("P7 base-rate protocol or provenance mismatch")

    def source_rows():
        with args.f2_candidates.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    sources = recover_sources(source_rows(), dev_base_ids=set(dev_list), reserved_base_ids=reserved)
    if {source["base_id"] for source in sources} != active:
        raise ValueError("raw history source coverage does not match independent F2 IDs")
    base_jobs, shortfalls = raw_base_rate_jobs(core, sources, per_cell=30, seed=base_manifest["seed"])
    base_rows = completed_base_rates(args.base_dir / "rows_private", base_jobs)
    if len(base_rows) != len(base_jobs) or base_manifest.get("jobs") != len(base_jobs):
        raise ValueError("P7 base-rate rows incomplete")
    _, base_report = summarize_raw_base_rates(base_jobs, [base_rows[i] for i in range(len(base_jobs))])
    if base_summary != {"stage": "p7_raw_base_rate", "complete": True, "jobs": len(base_jobs),
                        "sampling_shortfalls": shortfalls, **base_report}:
        raise ValueError("P7 base-rate summary does not match its rows")
    masks, combined = combine_check_masks(core, decisions, base_report, uniqueness_results=unique_results)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 check report already running") from None
        if (args.out / "summary_private.json").exists():
            raise ValueError("P7 check report already completed; do not overwrite")
        for attempt in range(10_000):
            output = args.out / f"check_masks_private.{attempt:04d}.jsonl"
            try:
                with output.open("x", encoding="utf-8") as handle:
                    os.chmod(output, 0o600)
                    for row in masks:
                        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("P7 mask output attempts exhausted")
        summary = {"stage": "p7_checks", "code_commit": args.code_commit, "items": len(core),
                   "updates": update_summary, "judges": judge_report, "base_rates": base_report,
                   "p12_uniqueness": unique_report, "combined": combined, "masks_file": output.name,
                   "masks_digest_private": file_digest(output)}
        _private_create(args.out / "summary_private.json", summary)
        print(json.dumps({"phase": "p7_checks_complete", "items": len(core),
                          "through_checks": combined["through_checks"], "unknown": combined["unknown"],
                          "cells_below_30": len(combined["postcheck_shortfalls"]),
                          "continue_despite_postcheck_shortfalls": True}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "candidate-summary", "update-dir", "core-dir", "qwen-judge-dir", "gemma-judge-dir",
                 "base-dir", "f2-candidates", "sealed-ids", "reserved-ids", "dev-ids", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--p12-report", type=Path)
    parser.add_argument("--p12-core-dir", type=Path)
    parser.add_argument("--without-uniqueness", action="store_true")
    parser.add_argument("--f2-seed", type=int, required=True)
    parser.add_argument("--code-commit", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
