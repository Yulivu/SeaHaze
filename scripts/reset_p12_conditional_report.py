#!/usr/bin/env python3
"""Build the P12 conditional-judge mask and historical count tables."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_p4_report import CONDITIONS as DEV_CONDITIONS
from scripts.reset_p11_a_dev import _private_create
from scripts.reset_p12_conditional import FIRST, THIRD, family_votes, load
from scripts.reset_p12_unique import completed, digest, read_json, read_rows
from seahaze.reset.p12_conditional import split_ids, summarize, truth
from seahaze.reset.p12_unique import build_jobs, item_masks
from seahaze.reset.revision_values import revision_value_status


def rescore(scored_files, datasets, masks):
    lookup = {(row["dataset"], str(row["item_id"])): row for row in masks}
    items = {(dataset, str(item["item_id"])): item for dataset, data in datasets.items() for item in data}
    if len(lookup) != len(masks) or set(lookup) != set(items):
        raise ValueError("P12 masks do not cover source items")
    seen, coverage, conditions, output = set(), defaultdict(set), defaultdict(set), {}
    for dataset, run, path in scored_files:
        for row in read_rows(path):
            item_key = dataset, str(row["item_id"])
            key = dataset, run, item_key[1], row["condition"]
            if item_key not in lookup or key in seen:
                raise ValueError("unknown or duplicate saved score")
            seen.add(key)
            coverage[(dataset, run, row["condition"])].add(item_key[1])
            conditions[(dataset, run)].add(row["condition"])
            item, mask = items[item_key], lookup[item_key]
            if any(row.get(field) != item.get(field) for field in ("base_id", "operation", "reset_type")):
                raise ValueError("saved score metadata does not match item")
            if not isinstance(row.get("valid"), bool) or not isinstance(row.get("gated_correct"), bool):
                raise ValueError("saved score lacks boolean gate")
            if not mask["design_valid"]:
                continue
            if mask["target_unique"] not in (0, 1):
                raise ValueError("design-valid item lacks P12 decision")
            different = revision_value_status(item) in {"not_applicable", "different"}
            subsets = ["design_valid"]
            if mask["target_unique"] == 1:
                subsets.append("design_and_unique")
            if different:
                subsets.append("design_and_distinct")
                if mask["target_unique"] == 1:
                    subsets.append("design_distinct_and_unique")
            for subset in subsets:
                counter = output.setdefault((dataset, run, subset, row["condition"]), Counter({
                    key: 0 for key in ("items", "correct", "invalid", "changed_n", "changed_correct",
                                       "keep_n", "keep_correct")
                }))
                counter["items"] += 1
                counter["correct"] += row["valid"] and row["gated_correct"]
                counter["invalid"] += not row["valid"]
                if row["operation"] in ("revoke", "revise"):
                    counter["changed_n"] += 1
                    counter["changed_correct"] += row["valid"] and row["gated_correct"]
                if row["operation"] == "keep":
                    counter["keep_n"] += 1
                    counter["keep_correct"] += row["valid"] and row["gated_correct"]
    if not any(dataset == "dev" for dataset, _ in conditions):
        raise ValueError("saved dev main table required")
    for (dataset, run), available in conditions.items():
        expected = set(DEV_CONDITIONS) if dataset == "dev" else {"none", "latest"}
        if available != expected:
            raise ValueError("saved condition coverage incomplete")
        expected_ids = {str(item["item_id"]) for item in datasets[dataset]}
        if any(coverage[(dataset, run, condition)] != expected_ids for condition in expected):
            raise ValueError("saved item coverage incomplete")
    return {"|".join(key): dict(value) for key, value in sorted(output.items())}


def selfcheck(jobs, sample_ids, votes, decisions, reviewed):
    sample = set(sample_ids)
    selected = [job for job in jobs if job["item_id"] in sample]
    if len(sample) != 100 or len(selected) != 100:
        raise ValueError("P12 self-check coverage incomplete")
    result = {}
    for family in (*FIRST, THIRD):
        judged = [job for job in selected if job["item_id"] in votes[family]]
        result[family] = {"judged": len(judged),
                          "correct": sum(votes[family][job["item_id"]] == truth(job) for job in judged),
                          "invalid": sum(votes[family][job["item_id"]] is None for job in judged)}
        if family in FIRST and (len(judged) != 100 or
                                any(result[family][key] != reviewed[family][key] for key in ("correct", "invalid"))):
            raise ValueError("P12 self-check no longer matches reviewed results")
    return {"events": 100, "judges": result,
            "majority_correct": sum(decisions[job["item_id"]] for job in selected)}


def run(args):
    info, source, source_manifest, jobs = load(args)
    datasets = {"dev": read_rows(args.dev_items), "core": read_rows(args.core_items)}
    if info["input_digests_private"] != {"dev": digest(args.dev_items), "core": digest(args.core_items)}:
        raise ValueError("P12 report datasets differ from reviewed inputs")
    rebuilt, mapping = build_jobs(datasets)
    if rebuilt != jobs:
        raise ValueError("P12 report job mismatch")
    votes = {}
    for family in (*FIRST, THIRD):
        config = read_json(args.out / family / "manifest_private.json")
        if (config.get("family") != family or config.get("code_commit") != info["code_commit"]
                or config.get("jobs_digest_private") != info["jobs_digest_private"]
                or config.get("backend") != "vllm" or config.get("thinking") is not False
                or config.get("temperature") != 0 or config.get("template_input") != "native_token_ids"
                or config.get("max_new_tokens") != 64):
            raise ValueError("P12 judge provenance mismatch")
        if family in FIRST:
            votes[family] = family_votes(args.out, source, source_manifest, jobs, family)
            if config["wanted"] != len(jobs) or len(votes[family]) != len(jobs):
                raise ValueError("P12 first-stage judge coverage incomplete")
        else:
            required = split_ids(jobs, votes[FIRST[0]], votes[FIRST[1]])
            rows = completed(args.out / family / "rows_private", jobs, family)
            votes[family] = {jobs[index]["item_id"]: row["vote"] for index, row in rows.items()}
            if config["wanted"] != len(required) or set(votes[family]) != required:
                raise ValueError("P12 conditional judge coverage incomplete")
    decisions, tables = summarize(jobs, votes[FIRST[0]], votes[FIRST[1]], votes[THIRD])
    sample_report = selfcheck(jobs, source_manifest["selfcheck_ids_private"], votes, decisions, info["selfcheck"])
    masks = item_masks(datasets, mapping, decisions)
    saved = []
    for value in args.scored:
        label, separator, path = value.partition("=")
        dataset, separator2, name = label.partition(":")
        if not separator or not separator2 or dataset not in datasets or not name:
            raise ValueError("scored files require dataset:run=path")
        saved.append((dataset, name, Path(path)))
    saved_results = rescore(saved, datasets, masks)
    mask_counts = {}
    for dataset in datasets:
        selected = [row for row in masks if row["dataset"] == dataset and row["design_valid"]]
        mask_counts[dataset] = {"design_valid": len(selected),
                                "unique": sum(row["target_unique"] == 1 for row in selected),
                                "nonunique": sum(row["target_unique"] == 0 for row in selected),
                                "unique_not_applicable": sum(row["unique_not_applicable"] for row in selected)}
        if mask_counts[dataset]["design_valid"] != mask_counts[dataset]["unique"] + mask_counts[dataset]["nonunique"]:
            raise ValueError("P12 uniqueness masks incomplete")
    report = {"stage": "p12_uniqueness", "complete": True, "protocol": "conditional_third_correctness_split",
              "new_core_gate_implemented": False, "families": [*FIRST, THIRD], "selfcheck_events": 100,
              "selfcheck": sample_report, "events": len(jobs), "third_judged": len(votes[THIRD]),
              "input_digests_private": info["input_digests_private"], "filter_counts": mask_counts,
              "vote_tables": tables, "saved_results": saved_results, "report_code_commit": args.report_code_commit,
              "notes": ["Third-judge rates, including self-check, are conditional on a first-two correctness split.",
                        "The third judge has not independently completed the 100-event self-check.",
                        "Existing replies are historical; no new generation is used in saved-score tables.",
                        "Same-value revisions are excluded in the distinct subsets.",
                        "P7 new-core conditional-judge integration is not yet complete."]}
    args.report_out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.report_out / "masks_private.json", {"items": masks})
    report["masks_digest_private"] = digest(args.report_out / "masks_private.json")
    _private_create(args.report_out / "report_private.json", report)
    print(json.dumps({"phase": "p12_conditional_report_complete", "events": len(jobs),
                      "third_judged": len(votes[THIRD]), "filter_counts": mask_counts}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("out", "dev-items", "core-items", "report-out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--report-code-commit", required=True)
    parser.add_argument("--scored", action="append", default=[])
    return run(parser.parse_args())


if __name__ == "__main__":
    main()
