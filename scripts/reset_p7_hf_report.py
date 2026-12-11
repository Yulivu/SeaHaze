#!/usr/bin/env python3
"""Aggregate an item-complete prefix of one P7 HF run; never mix runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _score
from scripts.reset_p4_report import SUBSETS
from scripts.reset_p7_hf_main import CONDITIONS, load_rows, validate_prefix
from scripts.reset_p11_a_dev import _private_create, validate_items
from seahaze.reset.design import filter_p7_rows, p7_design_valid
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.metrics import paired_by_base
from seahaze.reset.p7_reporting import metric_intervals
from seahaze.reset.p12_gate import require_three_passing_selfchecks

PAIRS = (
    ("v4-auto", "none"), ("v4-auto", "ledger"), ("v4-auto", "CICM-extended-auto"),
    ("v4-auto", "VS-inf"), ("v4-auto", "v4-random-20261209"), ("v4-given", "none"),
    ("v4-given", "v-steer-given-whole"), ("v4-given", "VS-inf-given"),
    ("v4-given", "CICM-extended-given"),
    ("v4-given", "CICM-original-given"), ("v4-given", "InstABoost-given"),
    ("CICM-original-given", "none"), ("InstABoost-given", "none"),
)
METRICS = ("target_score", "raw_score", "lva", "recurrence_rate", "keep_rate",
           "false_revoke_rate", "cross_use_rate", "composite_score", "invalid_rate")


def tables(scored: list[dict], *, draws: int, include_invalid: bool, include_nonunique: bool = False) -> dict:
    if any(row.get("target_unique") not in (0, 1) for row in scored):
        raise ValueError("P12 uniqueness annotation missing")
    selected = filter_p7_rows(scored, include_invalid=include_invalid)
    if not include_nonunique:
        selected = [row for row in selected if row["target_unique"] == 1]
    result = {}
    for subset, predicate in SUBSETS.items():
        rows = [row for row in selected if predicate(row)]
        conditions = {
            condition: metric_intervals([row for row in rows if row["condition"] == condition],
                                        draws=draws, include_invalid=include_invalid)
            for condition in CONDITIONS
        }
        contrasts = {}
        for left, right in PAIRS:
            indicators = [
                {**row, "false_revoke": bool(row["valid"] and not row["old_match"])}
                for row in rows if row["operation"] == "mention"
            ]
            def paired(data, metric, *, _left=left, _right=right):
                return paired_by_base(
                    data, left_condition=_left, right_condition=_right, metric=metric, draws=draws, seed=20261209,
                )
            contrasts[f"{left} minus {right}"] = {
                "target": paired(rows, "gated_correct"),
                "keep": paired([row for row in rows if row["operation"] == "keep"], "gated_correct"),
                "false_revoke": paired(indicators, "false_revoke"),
            }
        result[subset] = {"conditions": conditions, "paired": contrasts}
    return result


def markdown(report: dict) -> str:
    lines = [
        "# P7 HF main table", "",
        f"Run: `{report['run_id']}`; run code: `{report['run_code_commit']}`; "
        f"report code: `{report['report_code_commit']}`; backend: HF.",
        f"Complete item prefix: {report['complete_prefix']}/{report['total_items']}; "
        f"design-invalid included: {report['include_invalid']}; "
        f"nonunique included: {report.get('include_nonunique', False)}.",
        f"Ledger preparation: {report['ledger_quality']['parse_failures']} parsing failures in "
        f"{report['ledger_quality']['calls']} calls; "
        f"{report['ledger_quality']['items_with_parse_failures']} items affected. "
        "Failed updates were skipped; interpret ledger comparisons accordingly.",
        "All intervals resample base dialogues.",
    ]

    def value(metric, key):
        if not metric or metric[key] is None or metric["intervals"][key] is None:
            return "NA"
        ci = metric["intervals"][key]
        return f"{metric[key]:.4f} [{ci['low']:.4f}, {ci['high']:.4f}]"

    def difference(row):
        return "NA" if row is None else f"{row['mean']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"

    for name, table in report["tables"].items():
        lines.extend(["", f"## {name}", "", "| Condition | n | " + " | ".join(METRICS) + " |",
                      "|---|---:|" + "---:|" * len(METRICS)])
        for condition, metric in table["conditions"].items():
            lines.append(f"| {condition} | {metric.get('n', 0)} | "
                         + " | ".join(value(metric, key) for key in METRICS) + " |")
        lines.extend(["", "| Paired difference | target | keep | false revoke |", "|---|---:|---:|---:|"])
        for pair, row in table["paired"].items():
            lines.append(f"| {pair} | {difference(row['target'])} | {difference(row['keep'])} | "
                         f"{difference(row['false_revoke'])} |")
    return "\n".join(lines) + "\n"


def run(args):
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    validate_items(items)
    require_resolved_histories(items)
    manifest = json.loads((args.run_dir / "manifest_private.json").read_text(encoding="utf-8"))
    if (manifest.get("backend") != "huggingface" or manifest.get("conditions") != list(CONDITIONS)
            or manifest.get("items") != len(items) or manifest.get("max_new_tokens") != 64
            or manifest.get("thinking") is not False or manifest.get("temperature") != 0
            or manifest.get("items_digest_private") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("incompatible P7 HF run manifest")
    p12_report = json.loads((args.p12_report_dir / "report_private.json").read_text(encoding="utf-8"))
    require_three_passing_selfchecks(p12_report)
    masks_path = args.p12_report_dir / "masks_private.json"
    masks_raw = masks_path.read_bytes()
    if (p12_report.get("stage") != "p12_uniqueness" or p12_report.get("complete") is not True
            or p12_report.get("input_digests_private", {}).get("dev") != hashlib.sha256(raw).hexdigest()
            or p12_report.get("masks_digest_private") != hashlib.sha256(masks_raw).hexdigest()):
        raise ValueError("P12 dev mask provenance mismatch")
    masks = [entry for entry in json.loads(masks_raw)["items"] if entry["dataset"] == "dev"]
    by_id = {entry["item_id"]: entry for entry in masks}
    if len(by_id) != len(masks) or set(by_id) != {item["item_id"] for item in items}:
        raise ValueError("P12 dev mask coverage mismatch")
    if any(entry.get("target_unique") not in (0, 1) for entry in masks):
        raise ValueError("P12 dev mask decision missing")
    random.Random(manifest["seed"]).shuffle(items)
    rows = load_rows(args.run_dir / "rows_private", items, manifest["run_id"], manifest["code_commit"])
    validate_prefix(rows, items)
    complete = []
    for index, item in enumerate(items):
        if not all((index, condition) in rows for condition in CONDITIONS):
            break
        complete.append(item)
    if not complete:
        raise ValueError("no complete item prefix")
    clues = _clue_phrases(json.loads(args.phrase_table.read_text(encoding="utf-8")))
    scored = []
    for index, item in enumerate(complete):
        for condition in CONDITIONS:
            row = _score(item, rows[(index, condition)], clues)
            row["design_valid"] = int(p7_design_valid(item))
            if by_id[item["item_id"]]["design_valid"] != row["design_valid"]:
                raise ValueError("P12 design-valid mask disagreement")
            row["target_unique"] = by_id[item["item_id"]]["target_unique"]
            scored.append(row)
    report = {
        "run_id": manifest["run_id"], "run_code_commit": manifest["code_commit"],
        "report_code_commit": args.report_code_commit, "include_invalid": args.include_invalid,
        "include_nonunique": args.include_nonunique,
        "complete_prefix": len(complete), "total_items": len(items),
        "valid_prefix_items": sum(p7_design_valid(item) for item in complete),
        "ledger_quality": manifest["ledger_quality"], "bootstrap_draws": args.draws,
        "tables": tables(scored, draws=args.draws, include_invalid=args.include_invalid,
                         include_nonunique=args.include_nonunique),
    }
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "scored_private.json", {"rows": scored})
    _private_create(args.out / "report.json", report)
    with (args.out / "P7_HF_TABLE.md").open("x", encoding="utf-8") as handle:
        handle.write(markdown(report))
    print(json.dumps({"complete_prefix": len(complete), "valid_prefix_items": report["valid_prefix_items"]}))
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "phrase-table", "run-dir", "p12-report-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--report-code-commit", required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--include-invalid", action="store_true")
    parser.add_argument("--include-nonunique", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
