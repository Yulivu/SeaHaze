#!/usr/bin/env python3
"""Render P8 A1/A2 detection metrics without private text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parse_named(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def _fmt(value, digits: int = 4) -> str:
    return "NA" if value is None else f"{float(value):.{digits}f}"


def _metric_table(lines: list[str], title: str, values: dict) -> None:
    lines += [
        f"### {title}",
        "",
        "| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, metric in values.items():
        lines.append(
            f"| {group} | {metric['changed_items']} | "
            f"{_fmt(metric['exact_pair_recall'])} | "
            f"{_fmt(metric['update_only_pair_recall'])} | "
            f"{_fmt(metric['pair_precision'])} | "
            f"{_fmt(metric['keep_false_rate'])} | "
            f"{_fmt(metric['mention_false_rate'])} |"
        )
    lines.append("")


def run(args: argparse.Namespace) -> int:
    lines = [
        "# P8 A detection",
        "",
        "Exact recall requires both setting and update message indices.",
        "All rates are aggregate; no text is included.",
        "",
        "## Gate summary",
        "",
        "| Model | Method | Calls | Parse failures | Parse failure rate | Gate | Recall | Precision | False mark |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    reports = {}
    for model, path in args.model:
        report = json.loads(path.read_text(encoding="utf-8"))
        reports[model] = report
        for method, values in report["methods"].items():
            gate = values["gate"]
            lines.append(
                f"| {model} | {method.upper()} | {values['calls']} | "
                f"{values['parse_failures']} | {_fmt(values['parse_failure_rate'])} | "
                f"{'PASS' if gate['passed'] else 'FAIL'} | "
                f"{_fmt(gate['recall'])} | {_fmt(gate['precision'])} | "
                f"{_fmt(gate['false_mark_rate'])} |"
            )
    lines.append("")
    for model, report in reports.items():
        lines += [f"## {model}", ""]
        for method, values in report["methods"].items():
            lines += [f"## {model} {method.upper()}", ""]
            detector = values["detector"]
            _metric_table(lines, "Overall and slices", {
                "all": detector,
                "design_valid": detector["design_valid"],
                "qwen_judge_non_yes": detector["qwen_judge_non_yes"],
            })
            _metric_table(lines, "By type", detector["by_type"])
            _metric_table(lines, "By operation", detector["by_operation"])
            _metric_table(lines, "By ambiguity", detector["by_ambiguity"])
        d1 = next(iter(report["methods"].values()))["d1"]
        lines += [f"## {model} D-1 reference", ""]
        _metric_table(lines, "Overall and slices", {
            "all": d1,
            "design_valid": d1["design_valid"],
            "qwen_judge_non_yes": d1["qwen_judge_non_yes"],
        })
        _metric_table(lines, "By type", d1["by_type"])
        _metric_table(lines, "By operation", d1["by_operation"])
        _metric_table(lines, "By ambiguity", d1["by_ambiguity"])
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"models": sorted(reports)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", type=_parse_named, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
