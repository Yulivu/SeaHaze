#!/usr/bin/env python3
"""Score and aggregate the P5 B same-run reproduction without exposing text."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _metric, _score
from seahaze.reset.design import is_valid_type_operation
from seahaze.reset.metrics import paired_by_base

CONDITIONS = (
    "none",
    "latest",
    "ledger",
    "v4-auto",
    "CICM-extended-auto",
    "VS-inf",
    "v4-given",
    "v4-random-20261209",
)

PAIRS = (
    ("latest", "none"),
    ("ledger", "none"),
    ("v4-auto", "none"),
    ("CICM-extended-auto", "none"),
    ("VS-inf", "none"),
    ("v4-given", "none"),
    ("v4-random-20261209", "none"),
    ("v4-auto", "ledger"),
    ("v4-auto", "CICM-extended-auto"),
    ("v4-auto", "VS-inf"),
    ("v4-auto", "v4-random-20261209"),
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


def _complete_item_ids(items: list[dict], responses: list[dict]) -> set[str]:
    keys = {(str(row["item_id"]), str(row["condition"])) for row in responses}
    return {
        str(item["item_id"])
        for item in items
        if all((str(item["item_id"]), condition) in keys for condition in CONDITIONS)
    }


def _design_item_ids(items: list[dict], *, include_design_invalid: bool) -> set[str]:
    if include_design_invalid:
        return {str(item["item_id"]) for item in items}
    return {
        str(item["item_id"])
        for item in items
        if is_valid_type_operation(
            str(item["reset_type"]),
            str(item["operation"]),
        )
    }


def _condition_rows(rows: list[dict], condition: str) -> list[dict]:
    return [row for row in rows if row["condition"] == condition]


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
        selected = [row for row in rows if predicate(row)]
        mention_rows = [
            {
                **row,
                "false_revoke": bool(row["valid"] and not row["old_match"]),
            }
            for row in selected
            if row["operation"] == "mention"
        ]
        output[subset_name] = {
            "target": {
                f"{left}-{right}": _paired_metric(selected, left, right, "gated_correct")
                for left, right in PAIRS
            },
            "keep": {
                f"{left}-{right}": _paired_metric(
                    [row for row in selected if row["operation"] == "keep"],
                    left,
                    right,
                    "gated_correct",
                )
                for left, right in PAIRS
            },
            "mention_false_revoke": {
                f"{left}-{right}": _paired_metric(
                    mention_rows,
                    left,
                    right,
                    "false_revoke",
                )
                for left, right in PAIRS
            },
        }
    return output


def _dimension_tables(rows: list[dict], dimension: str) -> dict:
    values = sorted({str(row[dimension]) for row in rows if row.get(dimension) is not None})
    output = {}
    for value in values:
        selected = [row for row in rows if str(row.get(dimension)) == value]
        output[value] = {
            condition: _metric(_condition_rows(selected, condition))
            for condition in CONDITIONS
            if _condition_rows(selected, condition)
        }
    return output


def _dev_reference(path: Path, core_table: dict) -> dict:
    dev = json.loads(path.read_text(encoding="utf-8"))
    dev_conditions = dev["tables"]["all"]["conditions"]
    output = {}
    for condition in CONDITIONS:
        core = core_table.get(condition)
        reference = dev_conditions.get(condition)
        if core is None or reference is None:
            continue
        output[condition] = {
            "core": core,
            "dev": reference,
            "target_difference_core_minus_dev": (
                float(core["target_score"]) - float(reference["target_score"])
            ),
        }
    return output


def _fmt(value) -> str:
    return "NA" if value is None else f"{float(value):.4f}"


def _interval(value: dict | None) -> str:
    if value is None:
        return "NA"
    return f"{value['mean']:.4f} [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"


def _markdown(report: dict) -> str:
    lines = [
        "# P5 B same-run reproduction",
        "",
        f"- Complete items before design filtering: "
        f"{report['raw_complete_items']}/{report['total_items']}",
        f"- Design-invalid complete items excluded: {report['design_invalid_excluded']}",
        f"- Complete design-valid items: {report['complete_items']}",
        f"- Base dialogues represented: {report['base_dialogues']}",
        f"- Expected conditions: {len(CONDITIONS)}",
        "",
        "## All-item table",
        "",
        "| Condition | n | target (higher) | LVA (higher) | recurrence (lower) | "
        "keep (higher) | false revoke (lower) | cross use (lower) | "
        "composite (higher) | invalid (lower) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        value = report["tables"]["all"].get(condition)
        if value is None:
            continue
        lines.append(
            f"| {condition} | {value['n']} | {_fmt(value['target_score'])} | "
            f"{_fmt(value['lva'])} | {_fmt(value['recurrence_rate'])} | "
            f"{_fmt(value['keep_rate'])} | {_fmt(value['false_revoke_rate'])} | "
            f"{_fmt(value['cross_use_rate'])} | {_fmt(value['composite_score'])} | "
            f"{_fmt(value['invalid_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## Paired target differences",
            "",
            "| Pair | all | measurable v2 |",
            "|---|---:|---:|",
        ]
    )
    for left, right in PAIRS:
        key = f"{left}-{right}"
        lines.append(
            f"| {key} | {_interval(report['paired']['all']['target'].get(key))} | "
            f"{_interval(report['paired']['measurable_v2']['target'].get(key))} |"
        )
    if report.get("dev_reference"):
        lines.extend(
            [
                "",
                "## Core versus P4 dev",
                "",
                "The P4 dev run is a separate run; this comparison is descriptive.",
                "",
                "| Condition | core target | dev target | core - dev |",
                "|---|---:|---:|---:|",
            ]
        )
        for condition, value in report["dev_reference"].items():
            lines.append(
                f"| {condition} | {_fmt(value['core']['target_score'])} | "
                f"{_fmt(value['dev']['target_score'])} | "
                f"{_fmt(value['target_difference_core_minus_dev'])} |"
            )
    lines.extend(
        [
            "",
            "## Definitions",
            "",
            "- Target, LVA, keep, recurrence, false revoke, cross use and composite",
            "  use the P2 definitions.",
            "- Intervals resample base dialogues and use 2,000 draws.",
            "- Only items with all eight conditions in this run enter the tables.",
            "- Main tables exclude type-operation cells outside the frozen P5 design.",
            "- Private replies and item text are not written to the aggregate report.",
            "- For paired differences, a positive target difference favors the left condition.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    responses = []
    for path in args.responses:
        responses.extend(_read_jsonl(path))
    raw_complete_ids = _complete_item_ids(items, responses)
    design_ids = _design_item_ids(items, include_design_invalid=args.include_design_invalid)
    complete_ids = raw_complete_ids & design_ids
    if not complete_ids:
        raise ValueError("no item has all P5 B conditions")
    item_by_id = {str(item["item_id"]): item for item in items}
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    clues = _clue_phrases(table)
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
        selected = [row for row in scored if predicate(row)]
        tables[subset_name] = {
            condition: _metric(_condition_rows(selected, condition))
            for condition in CONDITIONS
            if _condition_rows(selected, condition)
        }
    report = {
        "total_items": len(items),
        "raw_complete_items": len(raw_complete_ids),
        "complete_items": len(complete_ids),
        "design_invalid_excluded": len(raw_complete_ids - complete_ids),
        "base_dialogues": len(
            {
                str(item_by_id[item_id]["base_id"])
                for item_id in complete_ids
            }
        ),
        "conditions_expected": list(CONDITIONS),
        "condition_counts": {
            condition: len(_condition_rows(scored, condition))
            for condition in CONDITIONS
        },
        "tables": tables,
        "by_type": _dimension_tables(scored, "reset_type"),
        "by_operation": _dimension_tables(scored, "operation"),
        "by_ambiguity": _dimension_tables(scored, "ambiguity"),
        "paired": _paired_table(scored),
        "dev_reference": _dev_reference(args.dev_report, tables["all"]) if args.dev_report else {},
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
    private_path = args.out / "p5_b_scored_rows_private.jsonl"
    with private_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    (args.out / "p5_b_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "P5_B_TABLE.md").write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "complete_items": len(complete_ids),
                "scored_rows": len(scored),
                "mean_invalid_rate": statistics.fmean(
                    float(not row["valid"])
                    for row in scored
                ),
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, action="append", required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--dev-report", type=Path)
    parser.add_argument("--include-design-invalid", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
