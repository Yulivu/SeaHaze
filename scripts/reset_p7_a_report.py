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
from seahaze.reset.metrics import paired_by_base
from seahaze.reset.p7_reporting import metric_intervals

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


def run(args: argparse.Namespace) -> int:
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    validate_items(items)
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
    report = {
        "run_id": manifest["run_id"], "run_code_commit": manifest["code_commit"],
        "report_code_commit": args.report_code_commit, "model": manifest["model_repo"],
        "backend": manifest["backend"], "include_invalid": args.include_invalid,
        "total_items": len(items), "design_valid_items": sum(p7_design_valid(item) for item in items),
        "condition_counts": dict(Counter(row["condition"] for row in scored)),
        "bootstrap_draws": args.draws,
        "tables": build_report(scored, draws=args.draws, include_invalid=args.include_invalid),
    }
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "scored_private.json", {"rows": scored})
    _private_create(args.out / "report.json", report)
    lines = [
        "# P11 A development behavior", "",
        f"Run: `{report['run_id']}`; run code: `{report['run_code_commit']}`; "
        f"report code: `{report['report_code_commit']}`.",
        f"P7 design-invalid included: {report['include_invalid']}. "
        f"Valid items: {report['design_valid_items']}/{report['total_items']}.",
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
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
