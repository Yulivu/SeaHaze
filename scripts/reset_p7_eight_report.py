#!/usr/bin/env python3
"""Score one P7 eight-condition run at both saved-token lengths."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _score
from scripts.reset_p4_report import SUBSETS
from scripts.reset_p7_eight_main import CONDITIONS, MAX_NEW, load_rows, select_items
from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.checks import validity_details
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.metrics import paired_by_base
from seahaze.reset.p7_reporting import metric_intervals
from seahaze.reset.p12_gate import require_three_passing_selfchecks

PAIRS = tuple(("v4-given", condition) for condition in CONDITIONS if condition != "v4-given") + (("latest", "none"),)


def score_rows(items, rows, masks, tokenizer, clues):
    result = {"full_256": [], "prefix_64": []}
    for index, item in enumerate(items):
        mask = masks[str(item["item_id"])] if masks is not None else None
        if mask is not None and (mask.get("design_valid") != 1 or mask.get("target_unique") not in (0, 1)):
            raise ValueError("invalid P12 decision for selected P7 item")
        for condition in CONDITIONS:
            row = rows[(index, condition)]
            ids, reply = row["output_token_ids_private"], row["reply_private"]
            if tokenizer.decode(ids, skip_special_tokens=True) != reply:
                raise ValueError("saved reply does not match its token IDs")
            copied = item["operation"] not in {"revoke", "revise"} and condition not in {"none", "latest"}
            if copied:
                none = rows[(index, "none")]
                if (row.get("copied_from") != "same_run_none_not_applicable"
                        or ids != none["output_token_ids_private"] or reply != none["reply_private"]):
                    raise ValueError("copied no-op condition differs from same-run none")
            elif row.get("copied_from") is not None:
                raise ValueError("unexpected copied intervention")
            for label, text in (("full_256", reply),
                                ("prefix_64", tokenizer.decode(ids[:64], skip_special_tokens=True))):
                scored = _score(item, {"condition": condition, "reply_private": text}, clues)
                reason = validity_details(text)["reason"]
                scored.update(design_valid=1, target_unique=mask["target_unique"] if mask else None,
                              generated_tokens=len(ids), scored_tokens=min(len(ids), 64) if label == "prefix_64"
                              else len(ids), hit_256_cap=len(ids) == MAX_NEW,
                              repeat_degenerate=reason in {"repeated_trigram", "dominant_word"})
                result[label].append(scored)
    return result


def tables(scored, *, draws, unique_only=False):
    if draws < 1:
        raise ValueError("bootstrap draws must be positive")
    selected = [row for row in scored if row.get("design_valid") == 1
                and (not unique_only or row.get("target_unique") == 1)]
    result = {}
    for subset, predicate in SUBSETS.items():
        rows = [row for row in selected if predicate(row)]
        metrics = {}
        for condition in CONDITIONS:
            condition_rows = [row for row in rows if row["condition"] == condition]
            metric = metric_intervals(condition_rows, draws=draws)
            if metric:
                metric["lengths"] = {"n": len(condition_rows),
                                     "mean_generated_tokens": statistics.fmean(r["generated_tokens"]
                                                                               for r in condition_rows),
                                     "mean_scored_tokens": statistics.fmean(r["scored_tokens"] for r in condition_rows),
                                     "median_scored_tokens": statistics.median(r["scored_tokens"]
                                                                               for r in condition_rows),
                                     "hit_256_cap": sum(r["hit_256_cap"] for r in condition_rows),
                                     "repeated_degenerate": sum(r["repeat_degenerate"] for r in condition_rows)}
            metrics[condition] = metric
        pairs = {}
        for left, right in PAIRS:
            def compare(values, metric="gated_correct", *, _left=left, _right=right):
                return paired_by_base(values, left_condition=_left, right_condition=_right,
                                      metric=metric, draws=draws, seed=20261209)
            mentions = [{**row, "false_revoke": bool(row["valid"] and not row["old_match"])}
                        for row in rows if row["operation"] == "mention"]
            pairs[f"{left} minus {right}"] = {
                "target": compare(rows),
                "changed": compare([row for row in rows if row["operation"] in {"revoke", "revise"}]),
                "keep": compare([row for row in rows if row["operation"] == "keep"]),
                "false_revoke": compare(mentions, "false_revoke"),
            }
        result[subset] = {"conditions": metrics, "paired": pairs}
    return result


def run(args):
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    manifest = json.loads((args.run_dir / "manifest_private.json").read_text(encoding="utf-8"))
    if (manifest.get("backend") != "huggingface" or manifest.get("conditions") != list(CONDITIONS)
            or manifest.get("items") != args.expected_items or manifest.get("max_new_tokens") != MAX_NEW
            or manifest.get("thinking") is not False or manifest.get("temperature") != 0
            or manifest.get("model_revision") != args.model.name
            or manifest.get("items_digest_private") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("incompatible P7 run manifest")
    masks = None
    if args.p12_report_dir is not None:
        mask_path = args.p12_report_dir / "masks_private.json"
        mask_raw = mask_path.read_bytes()
        p12 = json.loads((args.p12_report_dir / "report_private.json").read_text(encoding="utf-8"))
        require_three_passing_selfchecks(p12)
        if (p12.get("stage") != "p12_uniqueness" or p12.get("complete") is not True
                or p12.get("input_digests_private", {}).get("dev") != hashlib.sha256(raw).hexdigest()
                or p12.get("masks_digest_private") != hashlib.sha256(mask_raw).hexdigest()):
            raise ValueError("P12 mask provenance mismatch")
        entries = [entry for entry in json.loads(mask_raw)["items"] if entry["dataset"] == "dev"]
        masks = {str(entry["item_id"]): entry for entry in entries}
        if len(masks) != len(entries) or set(masks) != {str(item["item_id"]) for item in items}:
            raise ValueError("P12 dev mask coverage mismatch")
    items = select_items(items, args.expected_items)
    require_resolved_histories(items)
    random.Random(manifest["seed"]).shuffle(items)
    checkpoints = load_rows(args.run_dir / "rows_private", items, manifest["run_id"], manifest["code_commit"])
    complete = sum(all((index, condition) in checkpoints for condition in CONDITIONS) for index in range(len(items)))
    if not complete or (complete != len(items) and not args.allow_prefix):
        raise ValueError("P7 run is incomplete; explicit prefix option required")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    clues = _clue_phrases(json.loads(args.phrase_table.read_text(encoding="utf-8")))
    scored = score_rows(items[:complete], checkpoints, masks, tokenizer, clues)
    output = {"stage": "p7_eight_report", "run_id": manifest["run_id"], "run_code_commit": manifest["code_commit"],
              "report_code_commit": args.report_code_commit, "total_items": len(items), "complete_prefix": complete,
              "complete": complete == len(items), "generated_max_tokens": MAX_NEW, "bootstrap_draws": args.draws,
              "design_valid_only": True, "distinct_revisions_only": True, "target_unique_only": masks is not None,
              "tables": {label: tables(rows, draws=args.draws, unique_only=masks is not None)
                         for label, rows in scored.items()}}
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "scored_private.json", scored)
    _private_create(args.out / "report_private.json", output)
    print(json.dumps({"phase": "p7_eight_report_complete", "complete_prefix": complete,
                      "total_items": len(items), "lengths": len(scored)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "phrase-table", "run-dir", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--p12-report-dir", type=Path)
    parser.add_argument("--report-code-commit", required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--expected-items", type=int, default=395)
    parser.add_argument("--allow-prefix", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    main()
