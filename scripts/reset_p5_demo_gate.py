#!/usr/bin/env python3
"""Re-score saved API and open-model demo rows with the current validity gate."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from seahaze.reset.evaluation import score_responses
from seahaze.reset.metrics import summarize_rows


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _summary(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["condition"])].append(row)
    output = {}
    for condition, selected in sorted(grouped.items()):
        output[condition] = {
            "overall": {
                "n": len(selected),
                "gated_score": sum(bool(row["gated_correct"]) for row in selected) / len(selected),
                "raw_score": sum(bool(row["raw_correct"]) for row in selected) / len(selected),
                "invalid_rate": sum(not bool(row["valid"]) for row in selected) / len(selected),
            },
            "by_type": summarize_rows(selected, "reset_type"),
            "by_operation": summarize_rows(selected, "operation"),
        }
    return output


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.demo_items)
    by_id = {str(item["item_id"]): item for item in items}
    api_rows = [
        row
        for row in _read_jsonl(args.api_rows)
        if str(row["item_id"]) in by_id
    ]
    api_scored = score_responses(items, api_rows)
    report = {
        "demo_items": len(items),
        "api": _summary(api_scored),
        "open_models": {},
        "metric_definition": "gated_score is valid (>=1 word, non-degenerate, non-refusal) and correct.",
    }
    for name, path in args.model_rows:
        rows = [
            row
            for row in _read_jsonl(path)
            if str(row["item_id"]) in by_id
        ]
        report["open_models"][name] = _summary(score_responses(items, rows))
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "demo_gate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P5 demo results under the current validity gate",
        "",
        f"Demo items: {len(items)} (the saved API demo set: 189 original + 11 filled).",
        "",
        "| Source | none | latest |",
        "|---|---:|---:|",
    ]

    def metric(source, condition="none"):
        return source.get(condition, {}).get("overall", {}).get("gated_score")

    def fmt(value):
        return "NA" if value is None else f"{value:.4f}"

    lines.append(f"| API | {fmt(metric(report['api']))} | {fmt(metric(report['api'], 'latest'))} |")
    for name, values in report["open_models"].items():
        lines.append(f"| {name} | {fmt(metric(values))} | {fmt(metric(values, 'latest'))} |")
    lines += [
        "",
        "`gated_score` is the metric: valid reply (at least one word, non-refusal,",
        "non-degenerate) and the operation's correctness check.",
    ]
    (args.out / "DEMO_GATE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"demo_items": len(items), "api_rows": len(api_rows)}, indent=2))
    return 0


def _parse_model(value: str):
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("model must be NAME=PATH")
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-items", type=Path, required=True)
    parser.add_argument("--api-rows", type=Path, required=True)
    parser.add_argument("--model-rows", action="append", type=_parse_model, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
