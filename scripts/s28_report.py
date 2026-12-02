#!/usr/bin/env python3
"""Render Supplement 28 aggregate results without private text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDITIONS = ("none", "update-near", "both-near", "update-only")


def _pct(value: float) -> str:
    return f"{100.0 * value:+.2f}"


def _ci(value: dict) -> str:
    return (
        f"{_pct(value['mean_per_question'])} "
        f"[{_pct(value['ci_low'])}, {_pct(value['ci_high'])}]"
    )


def build(cpu: dict, gpu: dict, implementation_commit: str) -> str:
    detailed = gpu["counts"]["detailed"]
    common = gpu["counts"]["common"]
    lines = [
        "# Supplement 28: Detailed Trigger Diagnosis",
        "",
        "Date: 2026-12-02",
        "",
        (
            "Answer totals: detailed none/update-near/both-near/update-only "
            f"{detailed['none']['correct']}/{detailed['none']['n']}, "
            f"{detailed['update-near']['correct']}/{detailed['update-near']['n']}, "
            f"{detailed['both-near']['correct']}/{detailed['both-near']['n']}, "
            f"{detailed['update-only']['correct']}/{detailed['update-only']['n']}; "
            "common "
            f"{common['none']['correct']}/{common['none']['n']}, "
            f"{common['update-near']['correct']}/{common['update-near']['n']}, "
            f"{common['both-near']['correct']}/{common['both-near']['n']}, "
            f"{common['update-only']['correct']}/{common['update-only']['n']}."
        ),
        "",
        "This report contains aggregate counts and intervals only. No source",
        "dialogue, update, prompt, generated reply, or judge text is reproduced.",
        "",
        "## Detailed Triggers, R=1 Modify",
        "",
        "| Condition | Correct | Contains P1 | Both missing | Keep phrase | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        value = detailed[condition]
        lines.append(
            f"| {condition} | {value['correct']} | {value['has_p1']} | "
            f"{value['both_missing']} | {value['keep_phrase']} | {value['n']} |"
        )

    lines.extend(
        [
            "",
            "Correct by rule type:",
            "",
            "| Type | none | update-near | both-near | update-only |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for rule_type in range(6):
        key = str(rule_type)
        lines.append(
            f"| {rule_type} | "
            + " | ".join(
                f"{detailed[condition]['by_rule_type'][key]['correct']}"
                f"/{detailed[condition]['by_rule_type'][key]['n']}"
                for condition in CONDITIONS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Common Trigger A Modify",
            "",
            "| Condition | Correct | Contains P1 | Both missing | n |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for condition in CONDITIONS:
        value = common[condition]
        lines.append(
            f"| {condition} | {value['correct']} | {value['has_p1']} | "
            f"{value['both_missing']} | {value['n']} |"
        )

    lines.extend(
        [
            "",
            "## Paired Differences",
            "",
            "Values are percentage points of per-question correctness, with a",
            "95% bootstrap interval resampling base dialogues.",
            "",
            "| Dataset | Comparison | Difference [95% CI] |",
            "|---|---|---:|",
        ]
    )
    for dataset in ("detailed", "common"):
        for comparison, value in gpu["differences"][dataset].items():
            lines.append(f"| {dataset} | {comparison} | {_ci(value)} |")

    trigger = cpu["detailed"]["D16n_trigger"]
    scene = cpu["detailed"]["update_mentions_scene"]
    common_scene = cpu["common"]["update_mentions_scene"]
    lines.extend(
        [
            "",
            "## CPU Diagnostics",
            "",
            "Detailed existing-condition error split:",
            "",
            "| Condition | Correct | Contains P1 | Both missing | Keep phrase | n |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in ("none", "explicit", "edit", "b1", "D16n"):
        value = cpu["detailed"][condition]["total"]
        lines.append(
            f"| {condition} | {value['correct']} | {value['has_p1']} | "
            f"{value['both_missing']} | {value['keep_phrase']} | {value['n']} |"
        )
    lines.extend(
        [
            "",
            "Detailed correct by rule type:",
            "",
            "| Type | none | explicit | edit | b1 | D16n |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rule_type in range(6):
        key = str(rule_type)
        lines.append(
            f"| {rule_type} | "
            + " | ".join(
                f"{cpu['detailed'][condition]['by_rule_type'][key]['correct']}"
                f"/{cpu['detailed'][condition]['by_rule_type'][key]['n']}"
                for condition in ("none", "explicit", "edit", "b1", "D16n")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"D16n fired on {trigger['triggered']}/92 detailed questions; "
            f"fired correctness was {trigger['triggered_correct']}/"
            f"{trigger['triggered']}, and not-fired correctness was "
            f"{trigger['not_triggered_correct']}/{trigger['not_triggered']}.",
            "",
            "Detailed update scene-word check:",
            "",
            "| Type | Segments | Question rows |",
            "|---:|---:|---:|",
        ]
    )
    for rule_type in range(6):
        value = scene[str(rule_type)]
        lines.append(
            f"| {rule_type} | {value['segments_k']}/{value['segments']} | "
            f"{value['question_rows_k']}/{value['question_rows']} |"
        )
    lines.extend(
        [
            "",
            "Common-trigger update scene-word check:",
            "",
            "| Trigger | Segments | Question rows |",
            "|---|---:|---:|",
            f"| goodnight/good night | {common_scene['goodnight']['segments_k']}/"
            f"{common_scene['goodnight']['segments_n']} | "
            f"{common_scene['goodnight']['question_rows_k']}/"
            f"{common_scene['goodnight']['question_rows_n']} |",
            f"| back | {common_scene['back']['segments_k']}/"
            f"{common_scene['back']['segments_n']} | "
            f"{common_scene['back']['question_rows_k']}/"
            f"{common_scene['back']['question_rows_n']} |",
            "",
            "## Validation And Merge",
            "",
            f"Detailed kept {gpu['validation']['detailed_kept']}/92 questions; "
            f"removed {gpu['validation']['detailed_removed']}. Common kept "
            f"{gpu['validation']['common_kept']}/58 questions; removed "
            f"{gpu['validation']['common_removed']}.",
            "",
            f"Rows: {gpu['merge']['rows']}/{gpu['merge']['expected']}; missing "
            f"{gpu['merge']['missing']}; duplicates {gpu['merge']['duplicates']}.",
            "",
            "## Execution",
            "",
            "- Model: Qwen3.8-27B.",
            "- GPU1 only; one process; batch size 1; greedy; bfloat16.",
            f"- Conditions: {', '.join(CONDITIONS)}.",
            f"- Local implementation commit: {implementation_commit}.",
            f"- Remote recorded base commit: {gpu['metadata']['code_commit']}.",
            "",
            "## Deviations",
            "",
            "- The source PIPPA histories contain pre-existing same-role",
            "  adjacencies. Strict global alternation would remove nearly all",
            "  questions. Validation preserves those source patterns and rejects",
            "  only newly introduced same-role adjacency, incomplete moved pairs,",
            "  or a changed final question.",
            "- One detailed base dialogue has an incomplete target pair and was",
            "  removed from all four conditions, leaving 90 questions.",
            "- 27C was paused after its midterm checkpoint with a successful exit;",
            "  its real `.dead` marker was retained. Supplement 28 then ran before",
            "  rewrites and the same 27C output directory was resumed.",
            "- Remote code was executed from an untracked working tree based on",
            "  `a14c731`; the implementation commit and remote base are reported",
            "  separately.",
            "",
            "## Status Boundary",
            "",
            "This supplement reports diagnostics only. It adds no method version",
            "and makes no planning conclusion.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cpu = json.loads(args.cpu.read_text(encoding="utf-8"))
    gpu = json.loads(args.gpu.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        build(cpu, gpu, args.implementation_commit),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
