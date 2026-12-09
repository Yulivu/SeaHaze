#!/usr/bin/env python3
"""Aggregate the P4 J1-threshold trade-off table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _metric, _score


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fmt(value) -> str:
    return "NA" if value is None else f"{value:.4f}"


def run(args: argparse.Namespace) -> int:
    items = {str(item["item_id"]): item for item in _read_jsonl(args.items)}
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    clues = _clue_phrases(table)
    raw = []
    for path in args.responses:
        raw.extend(_read_jsonl(path))
    scored = []
    seen = set()
    for response in raw:
        if "threshold" not in response:
            continue
        item_id = str(response["item_id"])
        key = (item_id, str(response["condition"]), float(response["threshold"]))
        if key in seen or item_id not in items:
            continue
        seen.add(key)
        scored.append(
            {
                **_score(items[item_id], response, clues),
                "threshold": float(response["threshold"]),
            }
        )
    thresholds = sorted({float(row["threshold"]) for row in scored})
    table_rows = {}
    for threshold in thresholds:
        selected = [row for row in scored if float(row["threshold"]) == threshold]
        table_rows[f"{threshold:.1f}"] = {
            condition: _metric([row for row in selected if row["condition"] == condition])
            for condition in ("none", "v4-auto")
        }
    report = {
        "thresholds": table_rows,
        "definitions": {
            "gated_score": "valid and correct",
            "tradeoff": "v4-auto target_score versus keep_rate",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "j1_sweep_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P4 J1 threshold trade-off",
        "",
        "| Threshold | none target | v4-auto target | v4-auto LVA | v4-auto keep | v4-auto false revoke |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for threshold, values in table_rows.items():
        none = values.get("none", {})
        auto = values.get("v4-auto", {})
        lines.append(
            f"| {threshold} | {_fmt(none.get('target_score'))} | "
            f"{_fmt(auto.get('target_score'))} | {_fmt(auto.get('lva'))} | "
            f"{_fmt(auto.get('keep_rate'))} | {_fmt(auto.get('false_revoke_rate'))} |"
        )
    lines.extend(
        [
            "",
            "`target_score` is valid and correct across all operations; `keep_rate` is",
            "valid and correct on keep items; `false_revoke_rate` is the valid mention",
            "rate where the old behavior is absent. Thresholds are strictly greater",
            "than the listed J1 score.",
        ]
    )
    (args.out / "J1_TRADEOFF.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"thresholds": list(table_rows), "rows": len(scored)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, nargs="+", required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
