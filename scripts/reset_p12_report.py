#!/usr/bin/env python3
"""Report P12 vote tables and rescore saved historical results, without generation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.reset_p4_report import CONDITIONS as DEV_MAIN_CONDITIONS
from scripts.reset_p11_a_dev import _private_create
from scripts.reset_p12_unique import completed, digest, load_run, read_json, read_rows
from seahaze.reset.p12_unique import FAMILIES, build_jobs, item_masks, summarize


def rescore(scored_files, masks):
    """Return correct counts and denominators for both predeclared subsets."""
    lookup = {(row["dataset"], row["item_id"]): row for row in masks}
    if len(lookup) != len(masks):
        raise ValueError("duplicate P12 item masks")
    grouped = defaultdict(list)
    coverage = defaultdict(set)
    seen = set()
    for dataset, run, path in scored_files:
        for row in read_rows(path):
            key = (dataset, str(row["item_id"]))
            row_key = (dataset, run, key[1], row["condition"])
            if key not in lookup or row_key in seen:
                raise ValueError("saved scored rows have unknown or duplicate items")
            seen.add(row_key)
            coverage[(dataset, run, row["condition"])].add(key[1])
            if not isinstance(row.get("valid"), bool) or not isinstance(row.get("gated_correct"), bool):
                raise ValueError("saved scored row lacks valid/gated indicators")
            mask = lookup[key]
            if mask["design_valid"]:
                grouped[(dataset, run, "design_valid", row["condition"])].append(row)
                if mask["target_unique"] == 1:
                    grouped[(dataset, run, "design_and_unique", row["condition"])].append(row)
                elif mask["target_unique"] not in (0,):
                    raise ValueError("design-valid item lacks uniqueness decision")
    for (dataset, _, _), actual in coverage.items():
        expected = {item_id for mask_dataset, item_id in lookup if mask_dataset == dataset}
        if actual != expected:
            raise ValueError("saved scored condition does not cover its complete dataset")
    output = {}
    for key, rows in sorted(grouped.items()):
        changed = [row for row in rows if row["operation"] in ("revoke", "revise")]
        keep = [row for row in rows if row["operation"] == "keep"]
        output["|".join(key)] = {
            "items": len(rows), "changed_n": len(changed),
            "changed_correct": sum(row["valid"] and row["gated_correct"] for row in changed),
            "keep_n": len(keep), "keep_correct": sum(row["valid"] and row["gated_correct"] for row in keep),
        }
    return output


def run(args):
    manifest, jobs = load_run(args.run_dir)
    datasets = {"dev": read_rows(args.dev_items), "core": read_rows(args.core_items)}
    if manifest["input_digests_private"] != {"dev": digest(args.dev_items), "core": digest(args.core_items)}:
        raise ValueError("P12 input files differ from preparation")
    rebuilt, mapping = build_jobs(datasets)
    saved_mapping = read_json(args.run_dir / "item_mapping_private.json")["items"]
    expected_mapping = [{"dataset": key[0], "item_id": key[1], "job_id": value}
                        for key, value in sorted(mapping.items())]
    if rebuilt != jobs or saved_mapping != expected_mapping:
        raise ValueError("P12 prepared jobs or item mapping disagree with sources")
    audit = read_json(args.run_dir / "selfcheck_audit.json")
    if audit.get("complete") is not True or audit.get("reviewed") is not True:
        raise ValueError("P12 self-check audit is not complete")
    votes = {}
    for family in FAMILIES:
        family_manifest = read_json(args.run_dir / family / "manifest_private.json")
        if (family_manifest.get("family") != family or family_manifest.get("backend") != "vllm"
                or family_manifest.get("thinking") is not False or family_manifest.get("temperature") != 0
                or family_manifest.get("template_input") != "native_token_ids"
                or family_manifest.get("max_new_tokens") != 64
                or family_manifest.get("jobs_digest_private") != manifest["jobs_digest_private"]):
            raise ValueError("P12 judge provenance invalid")
        rows = completed(args.run_dir / family / "rows_private", jobs, family)
        if set(rows) != set(range(len(jobs))):
            raise ValueError("P12 judge coverage incomplete")
        votes[family] = {jobs[index]["item_id"]: row["vote"] for index, row in rows.items()}
    decisions, tables = summarize(jobs, votes)
    masks = item_masks(datasets, mapping, decisions)
    mask_counts = {}
    for dataset in datasets:
        selected = [row for row in masks if row["dataset"] == dataset and row["design_valid"]]
        mask_counts[dataset] = {"design_valid": len(selected),
                                "design_and_unique": sum(row["target_unique"] == 1 for row in selected),
                                "nonunique": sum(row["target_unique"] == 0 for row in selected),
                                "not_applicable_keep_control": sum(row["unique_not_applicable"] for row in selected)}
        if mask_counts[dataset]["design_valid"] != (mask_counts[dataset]["design_and_unique"]
                                                    + mask_counts[dataset]["nonunique"]):
            raise ValueError("P12 design-valid masks incomplete")
    saved = []
    for value in args.scored:
        label, separator, path = value.partition("=")
        dataset, separator2, run_name = label.partition(":")
        if not separator or not separator2 or dataset not in datasets or not run_name:
            raise ValueError("scored files require dataset:run=path")
        saved.append((dataset, run_name, Path(path)))
    if not any(dataset == "dev" for dataset, _, _ in saved):
        raise ValueError("P12 report requires the saved dev main-table rows")
    dev_conditions = defaultdict(set)
    for dataset, run_name, path in saved:
        if dataset == "dev":
            dev_conditions[run_name].update(row["condition"] for row in read_rows(path))
    if not any(conditions == set(DEV_MAIN_CONDITIONS) for conditions in dev_conditions.values()):
        raise ValueError("P12 saved dev main-table conditions incomplete")
    report = {"stage": "p12_uniqueness", "complete": True, "new_core_gate_implemented": True,
              "families": list(FAMILIES), "selfcheck_events": 100, "selfcheck": audit["selfcheck"],
              "events": len(jobs), "input_digests_private": manifest["input_digests_private"],
              "filter_counts": mask_counts, "vote_tables": tables,
              "saved_results": rescore(saved, masks), "report_code_commit": args.code_commit,
              "notes": ["Counts for existing focus events, deduplicated by dataset, history and setting.",
                        "Keep/control have no update; uniqueness is not applicable and mask passes.",
                        "Invalid judge responses are neither a numbered choice nor zero.",
                        "Confusion includes no-target as none and mention errors; no source text is reported.",
                        "P4 historical dev table used 48 output tokens and is not the P7 official table."]}
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "masks_private.json", {"items": masks})
    report["masks_digest_private"] = digest(args.out / "masks_private.json")
    _private_create(args.out / "report_private.json", report)
    print(json.dumps({"phase": "p12_report_complete", "events": len(jobs), "filter_counts": mask_counts,
                      "saved_result_tables": len(report["saved_results"])}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("run-dir", "dev-items", "core-items", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--scored", action="append", default=[])
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
