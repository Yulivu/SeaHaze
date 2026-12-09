#!/usr/bin/env python3
"""Publish aggregate composition tables for the F2 core."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _history_bucket(tokens: int) -> str:
    if tokens <= 8_000:
        return "8K"
    if tokens <= 16_000:
        return "16K"
    return "32K"


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    cells = Counter(
        (
            str(item["reset_type"]),
            str(item["operation"]),
            str(item["ambiguity"]),
            str(item["r_count"]),
            _history_bucket(int(item["history_tokens"])),
        )
        for item in items
    )
    rows = [
        {
            "reset_type": key[0],
            "operation": key[1],
            "ambiguity": key[2],
            "r_count": key[3],
            "history": key[4],
            "items": count,
        }
        for key, count in sorted(cells.items())
    ]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "core_composition_cells.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_type = Counter(str(item["reset_type"]) for item in items)
    by_operation = Counter(str(item["operation"]) for item in items)
    by_ambiguity = Counter(str(item["ambiguity"]) for item in items)
    by_r = Counter(str(item["r_count"]) for item in items)
    by_history = Counter(_history_bucket(int(item["history_tokens"])) for item in items)
    report = {
        "items": len(items),
        "base_dialogues": len({str(item["base_id"]) for item in items}),
        "history_units": len({str(item.get("history_id", item["item_id"])) for item in items}),
        "cells": len(cells),
        "by_type": dict(sorted(by_type.items())),
        "by_operation": dict(sorted(by_operation.items())),
        "by_ambiguity": dict(sorted(by_ambiguity.items())),
        "by_r": dict(sorted(by_r.items())),
        "by_history": dict(sorted(by_history.items())),
        "t2_by_operation": dict(sorted(Counter(
            str(item["operation"]) for item in items if item["reset_type"] == "T2"
        ).items())),
        "t5_by_operation": dict(sorted(Counter(
            str(item["operation"]) for item in items if item["reset_type"] == "T5"
        ).items())),
        "base_rate_check": "not_run",
        "judge_consistency_check": "not_run",
        "base_rate_reason": "F2 core artifacts contain no base-rate screen or judge rows.",
        "judge_reason": "F2 core items contain no judge labels or judge acceptance fields.",
    }
    (args.out / "core_composition.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P5 F2 core composition",
        "",
        f"- Items: {report['items']}",
        f"- Base dialogues: {report['base_dialogues']}",
        f"- History units: {report['history_units']}",
        f"- Non-empty composition cells: {report['cells']}",
        "",
        "Full CSV: `core_composition_cells.csv`",
        "",
        "| Type | Items |",
        "|---|---:|",
    ]
    lines += [f"| {key} | {value} |" for key, value in report["by_type"].items()]
    lines += ["", "| Operation | Items |", "|---|---:|"]
    lines += [f"| {key} | {value} |" for key, value in report["by_operation"].items()]
    lines += ["", "| Ambiguity | Items |", "|---|---:|"]
    lines += [f"| {key} | {value} |" for key, value in report["by_ambiguity"].items()]
    lines += ["", "| R | Items |", "|---|---:|"]
    lines += [f"| {key} | {value} |" for key, value in report["by_r"].items()]
    lines += ["", "| History | Items |", "|---|---:|"]
    lines += [f"| {key} | {value} |" for key, value in report["by_history"].items()]
    lines += [
        "",
        "## T2/T5 operation composition",
        "",
        f"- T2: {report['t2_by_operation']}",
        f"- T5: {report['t5_by_operation']}",
        "",
        "## Checks",
        "",
        "- Base-rate screen: not run for the F2 core.",
        "- Judge consistency check: not run for the F2 core; no judge labels are present.",
    ]
    (args.out / "CORE_COMPOSITION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
