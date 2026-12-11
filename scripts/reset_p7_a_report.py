#!/usr/bin/env python3
"""Report one P11 A paired dev run under the P7 design matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _score
from scripts.reset_p11_a_dev import _private_create, completed_pairs, validate_items
from seahaze.reset.design import filter_p7_rows, p7_design_valid
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.metrics import paired_by_base
from seahaze.reset.p7_reporting import metric_intervals
from seahaze.reset.p12_gate import require_three_passing_selfchecks
from seahaze.reset.revision_values import revision_value_status

CONDITIONS = ("none", "latest")


def score_rows(items: list[dict], pairs: dict[int, dict], clues: list) -> list[dict]:
    scored = []
    for index in sorted(pairs):
        item = items[index]
        for row in pairs[index]["rows"]:
            result = _score(item, row, clues)
            result["design_valid"] = int(p7_design_valid(item))
            scored.append(result)
    return scored


def group_rows(rows: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped["all"].append(row)
        for key in ("reset_type", "operation", "ambiguity", "history_tokens"):
            grouped[f"{key}={row.get(key, 'unknown')}"].append(row)
        count = int(row.get("r_count") or 0)
        grouped[f"r={'1' if count == 1 else 'ge4' if count >= 4 else 'other'}"].append(row)
    return dict(sorted(grouped.items()))


def build_report(scored: list[dict], *, draws: int, include_invalid: bool = False) -> dict:
    selected = filter_p7_rows(scored, include_invalid=include_invalid)
    result = {}
    for group, rows in group_rows(selected).items():
        result[group] = {
            "conditions": {
                condition: metric_intervals(
                    [row for row in rows if row["condition"] == condition],
                    draws=draws, include_invalid=include_invalid,
                ) for condition in CONDITIONS
            },
            "latest_minus_none": paired_by_base(
                rows, left_condition="latest", right_condition="none", draws=draws, seed=20261209,
            ),
        }
    return result


def select_for_report(items, scored, *, distinct_revisions_only=False, masks=None, include_invalid=False):
    if masks is not None and include_invalid:
        raise ValueError("P12 masks cannot include design-invalid items")
    ids = {str(item["item_id"]) for item in items}
    if len(ids) != len(items) or (masks is not None and set(masks) != ids):
        raise ValueError("P11-A item or mask coverage mismatch")
    selected = set()
    exclusions = Counter()
    for item in items:
        item_id = str(item["item_id"])
        if not p7_design_valid(item) and not include_invalid:
            exclusions["design_invalid"] += 1
            continue
        if distinct_revisions_only and revision_value_status(item) not in {"not_applicable", "different"}:
            exclusions["revision_not_distinct"] += 1
            continue
        if masks is not None:
            mask = masks[item_id]
            if mask.get("design_valid") != 1 or mask.get("target_unique") not in (0, 1):
                raise ValueError("invalid P12 decision for a design-valid item")
            if item["operation"] in {"keep", "control"} and mask["target_unique"] != 1:
                raise ValueError("P12 uniqueness is not applicable to keep/control")
            if mask["target_unique"] != 1:
                exclusions["not_unique"] += 1
                continue
        selected.add(item_id)
    filtered = [row for row in scored if str(row["item_id"]) in selected]
    keys = {(str(row["item_id"]), row["condition"]) for row in filtered}
    expected = {(item_id, condition) for item_id in selected for condition in CONDITIONS}
    if not selected or len(filtered) != len(expected) or keys != expected:
        raise ValueError("P11-A selected response coverage mismatch")
    return filtered, {"reported_items": len(selected), "exclusions": dict(exclusions)}


def read_p12_masks(directory, raw, items):
    mask_raw = (directory / "masks_private.json").read_bytes()
    info = json.loads((directory / "report_private.json").read_text(encoding="utf-8"))
    require_three_passing_selfchecks(info)
    if (info.get("stage") != "p12_uniqueness" or info.get("complete") is not True
            or info.get("input_digests_private", {}).get("dev") != hashlib.sha256(raw).hexdigest()
            or info.get("masks_digest_private") != hashlib.sha256(mask_raw).hexdigest()):
        raise ValueError("P12 mask provenance mismatch")
    entries = [entry for entry in json.loads(mask_raw)["items"] if entry["dataset"] == "dev"]
    masks = {str(entry["item_id"]): entry for entry in entries}
    if len(masks) != len(entries) or set(masks) != {str(item["item_id"]) for item in items}:
        raise ValueError("P12 dev mask coverage mismatch")
    return masks


def run(args: argparse.Namespace) -> int:
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    validate_items(items)
    require_resolved_histories(items)
    manifest = json.loads((args.run_dir / "manifest_private.json").read_text(encoding="utf-8"))
    if manifest.get("conditions") != list(CONDITIONS) or manifest.get("items") != len(items):
        raise ValueError("incompatible paired run manifest")
    if hashlib.sha256(raw).hexdigest() != manifest.get("items_digest_private"):
        raise ValueError("items differ from paired run manifest")
    pairs = completed_pairs(args.run_dir / "pairs_private", items)
    if len(pairs) != len(items):
        raise ValueError("paired run is incomplete")
    clues = _clue_phrases(json.loads(args.phrase_table.read_text(encoding="utf-8")))
    scored = score_rows(items, pairs, clues)
    p12_dir = getattr(args, "p12_report_dir", None)
    distinct = getattr(args, "distinct_revisions_only", False)
    masks = read_p12_masks(p12_dir, raw, items) if p12_dir is not None else None
    reported, selection = select_for_report(items, scored, distinct_revisions_only=distinct, masks=masks,
                                            include_invalid=args.include_invalid)
    report = {
        "run_id": manifest["run_id"], "run_code_commit": manifest["code_commit"],
        "report_code_commit": args.report_code_commit, "model": manifest["model_repo"],
        "backend": manifest["backend"], "include_invalid": args.include_invalid,
        "total_items": len(items), "design_valid_items": sum(p7_design_valid(item) for item in items),
        "condition_counts": dict(Counter(row["condition"] for row in scored)),
        "distinct_revisions_only": distinct, "p12_unique_only": masks is not None, **selection,
        "bootstrap_draws": args.draws,
        "tables": build_report(reported, draws=args.draws, include_invalid=args.include_invalid),
    }
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "scored_private.json", {"rows": scored, "reported_rows": reported})
    _private_create(args.out / "report.json", report)
    lines = [
        "# P11 A development behavior", "",
        f"Run: `{report['run_id']}`; run code: `{report['run_code_commit']}`; "
        f"report code: `{report['report_code_commit']}`.",
        f"P7 design-invalid included: {report['include_invalid']}. "
        f"Valid items: {report['design_valid_items']}/{report['total_items']}.",
        f"Distinct revisions: {distinct}; P12 uniqueness: {masks is not None}; "
        f"reported items: {selection['reported_items']}.",
        "Intervals resample base dialogues.", "",
    ]
    metrics = ("target_score", "raw_score", "lva", "recurrence_rate", "keep_rate",
               "false_revoke_rate", "cross_use_rate", "composite_score", "invalid_rate")

    def format_metric(metric, key):
        value, interval = metric[key], metric["intervals"][key]
        if value is None or interval is None:
            return "NA"
        return f"{value:.4f} [{interval['low']:.4f}, {interval['high']:.4f}]"

    for name, values in report["tables"].items():
        lines.extend([
            f"## {name}", "", f"Run `{report['run_id']}`; code `{report['run_code_commit']}`; "
            f"design-invalid included: {report['include_invalid']}.", "",
            "| Condition | n | " + " | ".join(metrics) + " |",
            "|---|---:|" + "---:|" * len(metrics),
        ])
        for condition, metric in values["conditions"].items():
            lines.append(f"| {condition} | {metric['n']} | " +
                         " | ".join(format_metric(metric, key) for key in metrics) + " |")
        pair = values["latest_minus_none"]
        if pair:
            lines += ["", f"Paired target latest − none (n={pair['items']}): {pair['mean']:.4f} "
                      f"[{pair['ci_low']:.4f}, {pair['ci_high']:.4f}]."]
        lines.append("")
    with (args.out / "P11_A_DEV_TABLE.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(json.dumps({
        "items": len(items), "valid_items": report["design_valid_items"], "groups": len(report["tables"]),
    }))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-code-commit", required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--include-invalid", action="store_true")
    parser.add_argument("--distinct-revisions-only", action="store_true")
    parser.add_argument("--p12-report-dir", type=Path)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
