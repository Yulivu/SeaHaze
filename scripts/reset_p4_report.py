#!/usr/bin/env python3
"""Aggregate the P4 same-run main table and paired comparisons."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _metric, _score
from seahaze.reset.metrics import paired_by_base

CONDITIONS = (
    "none",
    "latest",
    "explicit",
    "ledger",
    "rewrite-auto",
    "v4-auto",
    "VS-inf",
    "CICM-original-auto",
    "CICM-extended-auto",
    "InstABoost-auto",
    "v4-given",
    "v-steer-given-value",
    "v-steer-given-whole",
    "ledger-v4-auto",
    "ledger-v4-given",
    "v4-random-20261209",
    "v4-random-20261210",
    "v4-given-random-20261209",
    "v4-given-random-20261210",
)

PAIRS = (
    ("v4-auto", "none"),
    ("v4-auto", "ledger"),
    ("v4-auto", "CICM-extended-auto"),
    ("v4-auto", "VS-inf"),
    ("ledger-v4-auto", "ledger"),
    ("ledger-v4-auto", "v4-auto"),
    ("v4-given", "v-steer-given-value"),
    ("v4-given", "v-steer-given-whole"),
    ("v4-auto", "v4-random-20261209"),
    ("v4-auto", "v4-random-20261210"),
    ("v4-given", "v4-given-random-20261209"),
    ("v4-given", "v4-given-random-20261210"),
    ("explicit", "none"),
    ("v4-given", "none"),
)

SUBSETS = {
    "all": lambda row: True,
    "clue": lambda row: row["reset_type"] in {"T1", "T2", "T7", "T8"},
    "universal": lambda row: row["reset_type"] in {"T3", "T4", "T6"},
    "measurable_v2": lambda row: row["reset_type"] in {"T1", "T3", "T4", "T6", "T8"},
    "r1": lambda row: int(row.get("r_count") or 0) == 1,
    "r_ge_4": lambda row: int(row.get("r_count") or 0) >= 4,
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _complete_prefix(items: list[dict], responses: list[dict], conditions: tuple[str, ...]) -> list[dict]:
    keyed = {(str(row["item_id"]), str(row["condition"])) for row in responses}
    complete = []
    for item in items:
        item_id = str(item["item_id"])
        if not all((item_id, condition) in keyed for condition in conditions):
            break
        complete.append(item)
    return complete


def _condition_row(rows: list[dict], condition: str) -> list[dict]:
    return [row for row in rows if row["condition"] == condition]


def _subset_rows(rows: list[dict], predicate) -> list[dict]:
    return [row for row in rows if predicate(row)]


def _paired_metric(rows: list[dict], left: str, right: str, metric: str) -> dict | None:
    return paired_by_base(
        rows,
        left_condition=left,
        right_condition=right,
        metric=metric,
        draws=2_000,
        seed=20261209,
    )


def _paired_table(rows: list[dict]) -> dict:
    output = {}
    for subset_name, predicate in SUBSETS.items():
        selected = _subset_rows(rows, predicate)
        target = {}
        keep = {}
        hard_negative = {}
        for left, right in PAIRS:
            key = f"{left}-{right}"
            target[key] = _paired_metric(selected, left, right, "gated_correct")
            keep[key] = _paired_metric(
                [row for row in selected if row["operation"] == "keep"],
                left,
                right,
                "gated_correct",
            )
            mention_rows = []
            keyed = {(row["item_id"], row["condition"]): row for row in selected}
            for (_item_id, condition), row in keyed.items():
                if condition not in {left, right} or row["operation"] != "mention":
                    continue
                mention_rows.append(
                    {
                        **row,
                        "false_revoke": bool(row["valid"] and not row["old_match"]),
                    }
                )
            hard_negative[key] = _paired_metric(
                mention_rows,
                left,
                right,
                "false_revoke",
            )
        output[subset_name] = {
            "target": target,
            "keep": keep,
            "hard_negative_false_revoke": hard_negative,
        }
    return output


def _markdown(report: dict) -> str:
    def fmt(value):
        return "NA" if value is None else f"{value:.4f}"

    lines = [
        "# P4 same-run main table",
        "",
        f"Complete random prefix: `{report['complete_prefix_n']}/{report['total_items']}`.",
        "",
        "## Condition counts",
        "",
        "| Condition | rows |",
        "|---|---:|",
    ]
    for condition, count in report["condition_counts"].items():
        lines.append(f"| {condition} | {count} |")
    for subset_name in SUBSETS:
        lines.extend(
            [
                "",
                f"## Subset: {subset_name}",
                "",
                "| Condition | n | target | LVA | recurrence | keep | false revoke | invalid |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        lines[-2] = (
            "| Condition | n | target | LVA | recurrence | keep | false revoke | "
            "cross use | composite | invalid |"
        )
        lines[-1] = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        for condition in CONDITIONS:
            value = report["tables"][subset_name]["conditions"].get(condition)
            if value is None:
                continue
            lines.append(
                f"| {condition} | {value['n']} | {fmt(value['target_score'])} | "
                f"{fmt(value['lva'])} | {fmt(value['recurrence_rate'])} | "
                f"{fmt(value['keep_rate'])} | {fmt(value['false_revoke_rate'])} | "
                f"{fmt(value.get('cross_use_rate'))} | {fmt(value.get('composite_score'))} | "
                f"{fmt(value['invalid_rate'])} |"
            )
        paired = report.get("paired", {}).get(subset_name, {})
        if paired:
            lines.extend(
                [
                    "",
                    f"### Paired differences: {subset_name}",
                    "",
                    "| Pair | target | keep | hard-negative false revoke |",
                    "|---|---:|---:|---:|",
                ]
            )
            for pair in PAIRS:
                key = f"{pair[0]}-{pair[1]}"
                target_interval = paired["target"].get(key)
                keep_interval = paired["keep"].get(key)
                hard_interval = paired["hard_negative_false_revoke"].get(key)

                def interval_text(value):
                    if value is None:
                        return "NA"
                    return (
                        f"{value['mean']:.4f} "
                        f"[{value['ci_low']:.4f}, {value['ci_high']:.4f}]"
                    )

                lines.append(
                    f"| {key} | {interval_text(target_interval)} | "
                    f"{interval_text(keep_interval)} | {interval_text(hard_interval)} |"
                )
    lines.extend(
        [
            "",
            "## Definitions",
            "",
            "- All comparisons use only this same run.",
            "- LVA is valid-and-correct on revoke and revise items.",
            "- Keep is valid-and-correct on keep items.",
            "- Hard-negative difference is the per-item false-revoke indicator; lower is better.",
            "- Intervals resample base dialogues.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    responses = []
    for path in args.responses:
        responses.extend(_read_jsonl(path))
    complete = _complete_prefix(items, responses, CONDITIONS)
    complete_ids = {str(item["item_id"]) for item in complete}
    if not complete:
        raise ValueError("no complete item prefix")
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    clues = _clue_phrases(table)
    item_by_id = {str(item["item_id"]): item for item in items}
    deduplicated = {}
    for response in responses:
        item_id = str(response["item_id"])
        condition = str(response["condition"])
        if item_id not in complete_ids:
            continue
        deduplicated.setdefault((item_id, condition), response)
    scored = []
    for (item_id, condition), response in sorted(deduplicated.items()):
        scored.append(_score(item_by_id[item_id], {**response, "condition": condition}, clues))
    tables = {}
    for subset_name, predicate in SUBSETS.items():
        selected = _subset_rows(scored, predicate)
        tables[subset_name] = {
            "conditions": {
                condition: _metric(_condition_row(selected, condition))
                for condition in CONDITIONS
                if _condition_row(selected, condition)
            }
        }
    report = {
        "complete_prefix_n": len(complete),
        "total_items": len(items),
        "condition_counts": dict(sorted(Counter(row["condition"] for row in scored).items())),
        "conditions_expected": list(CONDITIONS),
        "same_run": True,
        "tables": tables,
        "paired": _paired_table(scored),
        "definitions": {
            "target": "valid and correct over all operations",
            "lva": "valid and correct over revoke and revise",
            "recurrence": "valid and old behavior present over revoke and revise",
            "keep": "valid and correct over keep",
            "false_revoke": "valid and old behavior absent over mention",
            "interval": "95% base-dialogue bootstrap",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    json_path = args.out / "p4_main_report.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path = args.out / "P4_MAIN_TABLE.md"
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"complete_prefix_n": len(complete), "report": str(json_path)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, action="append", required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
