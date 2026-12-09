#!/usr/bin/env python3
"""Assemble the P5 aggregate report from saved aggregate-only artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value, digits: int = 4) -> str:
    return "NA" if value is None else f"{float(value):.{digits}f}"


def _interval(value: dict | None) -> str:
    if value is None:
        return "NA"
    return f"{value['mean']:.4f} [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"


def _markdown(report: dict) -> str:
    b = report["b"]
    detection = report["detection"]
    core = report["core"]
    lines = [
        "# ACL_SeaHaze P5 final report",
        "",
        f"Code snapshot: `{report['code_commit']}`.",
        "",
        "## Run boundaries",
        "",
        f"- Same-run P5 B sample: {report['sample']['sampled_items']} items from "
        f"{report['sample']['base_dialogues']} base dialogues, seed "
        f"`{report['sample']['seed']}`.",
        f"- Eight conditions per item: {', '.join(b['conditions_expected'])}.",
        f"- Complete B items: {b['complete_items']}/{b['total_items']}.",
        "- The P4 dev comparison is descriptive across separate runs.",
        "- No network API was called in P5 B; saved API demo rows were re-scored.",
        "",
        "## P5 B detection",
        "",
        f"- Items: {detection['items']}",
        f"- Scanned user messages: {detection['scan_user_messages']}",
        f"- J1 pairs: {detection['j1_pairs']}",
        f"- Threshold: {detection['threshold']}",
    ]
    metrics = detection["metrics"]
    exact = metrics["changed_exact_pair"]
    target = metrics["changed_target_hit"]
    lines += [
        f"- Exact changed pairs: {exact['k']}/{exact['n']}",
        f"- Changed target-message hits: {target['k']}/{target['n']}",
        f"- Keep items with any false detection: "
        f"{metrics['keep_any_false']['k']}/{metrics['keep_any_false']['n']}",
        f"- Mention items with any false detection: "
        f"{metrics['mention_any_false']['k']}/{metrics['mention_any_false']['n']}",
        "- Exact pairs and target hits are higher-better; false detections are lower-better.",
        "",
        "## Qwen ledger",
        "",
        f"- Answer rows: {report['ledger']['jobs']}",
        f"- Status counts: {report['ledger']['status_counts']}",
        f"- Update calls: {report['ledger']['ledger']['calls']}",
        f"- Parsed updates: "
        f"{report['ledger']['ledger']['calls'] - report['ledger']['ledger']['failures']}/"
        f"{report['ledger']['ledger']['calls']}",
        f"- Parse failures: {report['ledger']['ledger']['failures']}",
        "",
        "## P5 B same-run table",
        "",
        "| Condition | n | target (higher) | LVA (higher) | recurrence (lower) | "
        "keep (higher) | false revoke (lower) | cross use (lower) | "
        "composite (higher) | invalid (lower) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, value in b["tables"]["all"].items():
        lines.append(
            f"| {condition} | {value['n']} | {_fmt(value['target_score'])} | "
            f"{_fmt(value['lva'])} | {_fmt(value['recurrence_rate'])} | "
            f"{_fmt(value['keep_rate'])} | {_fmt(value['false_revoke_rate'])} | "
            f"{_fmt(value['cross_use_rate'])} | {_fmt(value['composite_score'])} | "
            f"{_fmt(value['invalid_rate'])} |"
        )
    lines += [
        "",
        "## P5 B paired target differences",
        "",
        "Positive target differences favor the left condition.",
        "",
        "| Pair | all | measurable v2 |",
        "|---|---:|---:|",
    ]
    for pair, value in b["paired"]["all"]["target"].items():
        lines.append(
            f"| {pair} | {_interval(value)} | "
            f"{_interval(b['paired']['measurable_v2']['target'].get(pair))} |"
        )
    if b.get("dev_reference"):
        lines += [
            "",
            "## Core versus P4 dev",
            "",
            "| Condition | core target | dev target | core - dev |",
            "|---|---:|---:|---:|",
        ]
        for condition, value in b["dev_reference"].items():
            lines.append(
                f"| {condition} | {_fmt(value['core']['target_score'])} | "
                f"{_fmt(value['dev']['target_score'])} | "
                f"{_fmt(value['target_difference_core_minus_dev'])} |"
            )
    lines += [
        "",
        "## Core checks",
        "",
        f"- All core items: {core['core_items']}",
        f"- Candidate generated updates/mentions: {core['candidate_items']}",
        f"- Candidate coverage by both judges: {_fmt(core['judged_item_coverage'], 6)}",
        f"- Flagged base-rate items: {core['flagged_items']} "
        f"({_fmt(core['flagged_item_rate'], 6)})",
        f"- Disputed items: {core['disputed_items']} "
        f"({_fmt(core['disputed_item_rate'], 6)})",
        f"- Items through checks: {core['passed_items']} "
        f"({_fmt(core['passed_item_rate'], 6)})",
        f"- Fleiss kappa: {_fmt(core['judge_fleiss_kappa'], 6)}",
        "- Coverage and through-check rates are higher-better; flagged and disputed rates are lower-better.",
        "",
        "### Flagged base-rate cells",
        "",
        "| Cell | Base n | Base rate | Core items |",
        "|---|---:|---:|---:|",
    ]
    flagged = [row for row in core["base_cells"] if row["flagged"]]
    if flagged:
        for row in flagged:
            lines.append(
                f"| {row['cell']} | {row['n_base']} | "
                f"{_fmt(row['base_rate'])} | {row['core_items']} |"
            )
    else:
        lines.append("| None | 0 | NA | 0 |")
    lines += [
        "",
        "## Demo",
        "",
        "Both columns are higher-better.",
        "",
        "| Source | none | latest |",
        "|---|---:|---:|",
    ]
    demo = report["demo"]
    api = demo["api"]
    lines.append(
        f"| API | {_fmt(api['none']['overall']['gated_score'])} | "
        f"{_fmt(api['latest']['overall']['gated_score'])} |"
    )
    for name, values in sorted(demo["open_models"].items()):
        lines.append(
            f"| {name} | {_fmt(values['none']['overall']['gated_score'])} | "
            f"{_fmt(values['latest']['overall']['gated_score'])} |"
        )
    forum = report["forum"]
    lines += [
        "",
        "## Forum cleaning pilot",
        "",
        f"- Source rows: {forum['rows']}",
        f"- Source threads: {forum['threads']}",
        f"- One-on-one threads: {forum['funnel'].get('one_on_one', 0)}",
        f"- At least 30 messages: {forum['funnel'].get('messages_ge_minimum', 0)}",
        f"- No adult metadata marker: {forum['funnel'].get('no_adult_marker', 0)}",
        f"- No conservative minor keyword: {forum['funnel'].get('no_minor_keyword', 0)}",
        f"- Strict alternation: {forum['funnel'].get('strict_alternation', 0)}",
        f"- In 3K-32K token window: {forum['funnel'].get('token_window', 0)}",
        f"- Cleaned private dialogues written: {forum['written_dialogues']}",
        "",
        "## Deviations and limits",
        "",
    ]
    for item in report["deviations"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "Aggregate reports contain no dialogue, update, reply, or judge text.",
        "No checksum is reported.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    report = {
        "code_commit": args.code_commit,
        "sample": _read(args.sample),
        "detection": _read(args.detection),
        "ledger": _read(args.ledger),
        "b": _read(args.b_report),
        "core": _read(args.core_checks),
        "demo": _read(args.demo),
        "forum": _read(args.forum),
        "deviations": args.deviation,
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "p5_final_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "P5_FINAL_REPORT.md").write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "complete_b_items": report["b"]["complete_items"],
                "core_through_checks": report["core"]["passed_items"],
                "report": str(args.out / "P5_FINAL_REPORT.md"),
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--detection", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--b-report", type=Path, required=True)
    parser.add_argument("--core-checks", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--forum", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--deviation", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
