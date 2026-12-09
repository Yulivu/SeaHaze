#!/usr/bin/env python3
"""Aggregate the P4 given-position comparison with same-run paired intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _metric, _score
from seahaze.reset.metrics import paired_by_base

CONDITIONS = (
    "none",
    "v4-given",
    "v-steer-given-whole",
    "VS-inf-given",
    "CICM-extended-given",
    "CICM-original-given",
    "InstABoost-given",
    "v4-given-g1",
    "v4-given-no-protect",
)

PAIRS = (
    ("v4-given", "none"),
    ("v-steer-given-whole", "none"),
    ("VS-inf-given", "none"),
    ("CICM-extended-given", "none"),
    ("CICM-original-given", "none"),
    ("InstABoost-given", "none"),
    ("v4-given-g1", "none"),
    ("v4-given-no-protect", "none"),
    ("v4-given", "v-steer-given-whole"),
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


def _fmt(value) -> str:
    return "NA" if value is None else f"{value:.4f}"


def _interval(value) -> str:
    if value is None:
        return "NA"
    return f"{value['mean']:.4f} [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"


def _markdown(report: dict) -> str:
    lines = ["# P4 given-position comparison", ""]
    lines.extend(
        [
            "## All items",
            "",
            "| Condition | n | target | LVA | recurrence | keep | false revoke | cross use | composite | invalid |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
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
            "## Same-run paired differences",
            "",
            "| Pair | target | keep | hard-negative false revoke |",
            "|---|---:|---:|---:|",
        ]
    )
    for left, right in PAIRS:
        key = f"{left}-{right}"
        lines.append(
            f"| {key} | {_interval(report['paired'].get(key, {}).get('target'))} | "
            f"{_interval(report['paired'].get(key, {}).get('keep'))} | "
            f"{_interval(report['paired'].get(key, {}).get('hard_negative_false_revoke'))} |"
        )
    lines.extend(
        [
            "",
            "## Definitions",
            "",
            "- Gated score is valid and correct.",
            "- Intervals resample base dialogues.",
            "- All rows in this table come from the same item-sharded run.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    items = {str(item["item_id"]): item for item in _read_jsonl(args.items)}
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    clues = _clue_phrases(table)
    responses = []
    for path in args.responses:
        responses.extend(_read_jsonl(path))
    dedup = {}
    for response in responses:
        key = (str(response["item_id"]), str(response["condition"]))
        dedup.setdefault(key, response)
    scored = [
        _score(items[item_id], response, clues)
        for (item_id, _condition), response in sorted(dedup.items())
        if item_id in items
    ]
    tables = {}
    for subset, predicate in SUBSETS.items():
        selected = [row for row in scored if predicate(row)]
        tables[subset] = {
            condition: _metric([row for row in selected if row["condition"] == condition])
            for condition in CONDITIONS
            if any(row["condition"] == condition for row in selected)
        }
    paired = {}
    for left, right in PAIRS:
        key = f"{left}-{right}"
        paired[key] = {
            "target": paired_by_base(
                scored,
                left_condition=left,
                right_condition=right,
                metric="gated_correct",
                draws=args.draws,
                seed=args.seed,
            ),
            "keep": paired_by_base(
                [row for row in scored if row["operation"] == "keep"],
                left_condition=left,
                right_condition=right,
                metric="gated_correct",
                draws=args.draws,
                seed=args.seed,
            ),
            "hard_negative_false_revoke": paired_by_base(
                [
                    {**row, "false_revoke": bool(row["valid"] and not row["old_match"])}
                    for row in scored
                    if row["operation"] == "mention"
                ],
                left_condition=left,
                right_condition=right,
                metric="false_revoke",
                draws=args.draws,
                seed=args.seed,
            ),
        }
    report = {
        "conditions": list(CONDITIONS),
        "tables": tables,
        "paired": paired,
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
    (args.out / "given_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / "GIVEN_TABLE.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"conditions": list(CONDITIONS), "rows": len(scored)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, nargs="+", required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20261209)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
