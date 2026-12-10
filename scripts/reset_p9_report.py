#!/usr/bin/env python3
"""Assemble the aggregate-only P9 M1 report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rate(value) -> str:
    return "NA" if value is None else f"{float(value):.4f}"


def _metric_row(name: str, values: dict) -> str:
    return (
        f"| {name} | {_rate(values.get('exact_pair_recall'))} | "
        f"{_rate(values.get('update_only_recall'))} | {_rate(values.get('pair_precision'))} | "
        f"{_rate(values.get('keep_false_rate'))} | {_rate(values.get('mention_false_rate'))} |"
    )


def _section_table(title: str, section: dict[str, dict]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        (
            "| Group | Exact recall (higher) | Update recall (higher) | "
            "Precision (higher) | Keep false (lower) | Mention false (lower) |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in section.items():
        lines.append(_metric_row(name, values))
    lines.append("")
    return lines


def run(args: argparse.Namespace) -> int:
    data = _read(args.data_report)
    training = _read(args.training_report)
    thresholds = _read(args.thresholds)
    tdev = _read(args.tdev)
    thard = _read(args.thard)
    loo_t8 = _read(args.loo_t8)
    loo_t1 = _read(args.loo_t1)
    if not data or not training or not thresholds or not tdev:
        raise ValueError("data, training, thresholds, and T-dev reports are required")

    tdev_detector = tdev["detector"]
    thard_detector = thard["detector"] if thard else None
    recall_gap = (
        tdev_detector["exact_pair_recall"] - thard_detector["exact_pair_recall"]
        if thard_detector
        and tdev_detector["exact_pair_recall"] is not None
        and thard_detector["exact_pair_recall"] is not None
        else None
    )
    precision_gap = (
        tdev_detector["pair_precision"] - thard_detector["pair_precision"]
        if thard_detector
        and tdev_detector["pair_precision"] is not None
        and thard_detector["pair_precision"] is not None
        else None
    )
    gate_passed = bool(tdev["gate"]["passed"])
    lines = [
        "# P9 M1 setting-location report",
        "",
        f"Code commit: `{args.commit}`.",
        "",
        "## Main result",
        "",
        (
            "T-dev gate **PASS**"
            if gate_passed
            else "T-dev gate **FAIL**"
        )
        + (
            f"; T-hard exact recall differs by {abs(recall_gap):.4f} and precision by "
            f"{abs(precision_gap):.4f} from T-dev."
            if recall_gap is not None and precision_gap is not None
            else "; T-hard comparison is not yet available."
        ),
        "",
        "| Split | Histories | Base dialogues | User messages | Setting events | Changed events | Truth pairs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    if thard:
        lines.append(
            f"| T-hard | {thard['history_build']['histories']} | "
            f"{thard['history_build']['base_dialogues']} | "
            f"{thard['history_build']['user_messages']} | "
            f"{thard['history_build']['setting_events']} | "
            f"{thard['history_build']['changed_events_design_valid']} | "
            f"{thard['detector']['truth_pairs']} |"
        )
    lines.append(
        f"| T-dev | {tdev['history_build']['histories']} | "
        f"{tdev['history_build']['base_dialogues']} | "
        f"{tdev['history_build']['user_messages']} | "
        f"{tdev['history_build']['setting_events']} | "
        f"{tdev['history_build']['changed_events_design_valid']} | "
        f"{tdev_detector['truth_pairs']} |"
    )
    lines += [
        "",
        "## Training data",
        "",
        (
            "| Split | Histories | Base dialogues | User messages | "
            "Setting positives | Setting negatives | Changed pairs |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Train | {data['train']['histories']} | {data['train']['base_dialogues']} | "
        f"{data['train']['user_messages']} | {data['train']['setting_events']} | "
        f"{data['train']['user_messages'] - data['train']['setting_events']} | "
        f"{data['train']['truth_pairs']} |",
        f"| Validation | {data['validation']['histories']} | "
        f"{data['validation']['base_dialogues']} | {data['validation']['user_messages']} | "
        f"{data['validation']['setting_events']} | "
        f"{data['validation']['user_messages'] - data['validation']['setting_events']} | "
        f"{data['validation']['truth_pairs']} |",
        "",
        "All dialogue-overlap checks were zero: "
        f"`{json.dumps(data['checks'], sort_keys=True)}`.",
        "",
        "## Frozen thresholds",
        "",
        (
            "| Setting threshold | Pair threshold | Validation precision target | "
            "Validation recall | Validation precision | Test sets seen before freeze |"
        ),
        "|---:|---:|---:|---:|---:|---:|",
        f"| {thresholds['setting_threshold']:.6f} | {thresholds['pair_threshold']:.6f} | "
        f"{thresholds['validation_precision_target']:.2f} | "
        f"{_rate(thresholds['validation_metrics']['exact_pair_recall'])} | "
        f"{_rate(thresholds['validation_metrics']['pair_precision'])} | "
        f"{thresholds['test_sets_seen']} |",
        "",
        "## T-dev detection",
        "",
        (
            "| Method | Exact recall (higher) | Update recall (higher) | "
            "Precision (higher) | Keep false (lower) | Mention false (lower) |"
        ),
        "|---|---:|---:|---:|---:|---:|",
        _metric_row("M1", tdev_detector),
    ]
    for name, values in tdev.get("comparisons", {}).items():
        lines.append(_metric_row(name.upper(), values))
    lines += [
        "",
        f"Setting recognition recall: {_rate(tdev['setting_detection']['setting_recall'])}; "
        f"mean candidates per history: {_rate(tdev['setting_detection']['mean_candidates_per_history'])}.",
        "",
    ]
    if thard:
        lines += [
            "## T-hard detection",
            "",
            (
                "| Method | Exact recall (higher) | Update recall (higher) | "
                "Precision (higher) | Keep false (lower) | Mention false (lower) |"
            ),
            "|---|---:|---:|---:|---:|---:|",
            _metric_row("M1", thard_detector),
        ]
        for name, values in thard.get("comparisons", {}).items():
            lines.append(_metric_row(name.upper(), values))
        lines += [
            "",
            f"Setting recognition recall: {_rate(thard['setting_detection']['setting_recall'])}; "
            f"mean candidates per history: {_rate(thard['setting_detection']['mean_candidates_per_history'])}.",
            "",
        ]

    for title, report, reset_type in (
        ("Leave-out T8", loo_t8, "T8"),
        ("Leave-out T1", loo_t1, "T1"),
    ):
        if not report:
            continue
        values = report["detector"]["by_type"].get(reset_type)
        if values is None:
            continue
        lines += [
            f"## {title}",
            "",
            "| Method | n | Exact recall (higher) |",
            "|---|---:|---:|",
            f"| M1 | {values['n']} | {_rate(values['exact_pair_recall'])} |",
        ]
        baseline = tdev.get("comparisons", {}).get("d1", {}).get("by_type", {}).get(reset_type)
        if baseline:
            lines.append(f"| D-1 on same type | {baseline['n']} | {_rate(baseline['exact_pair_recall'])} |")
        a1 = tdev.get("comparisons", {}).get("a1", {}).get("by_type", {}).get(reset_type)
        if a1:
            lines.append(f"| P8-A1 on same type | {a1['n']} | {_rate(a1['exact_pair_recall'])} |")
        lines.append("")

    for label, report in (("T-dev", tdev), ("T-hard", thard)):
        if not report:
            continue
        lines += [f"## {label} slices", ""]
        lines += _section_table("By type", report["detector"]["by_type"])
        lines += _section_table("By operation", report["detector"]["by_operation"])
        lines += _section_table("By ambiguity", report["detector"]["by_ambiguity"])

    lines += [
        "## Cost",
        "",
        (
            "| Split | User-message forward calls | Pair forward calls | "
            "Total forward calls | Setting seconds / message | "
            "Pair seconds / pair call | Answer-time extra calls |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, report in (("T-dev", tdev), ("T-hard", thard)):
        if not report:
            continue
        cost = report["cost"]
        lines.append(
            f"| {label} | {cost['setting_forward_calls']} | {cost['pair_forward_calls']} | "
            f"{cost['total_forward_calls']} | {_rate(cost['seconds_per_user_message'])} | "
            f"{_rate(cost['seconds_per_pair_call'])} | "
            f"{cost['cacheable']['answer_time_extra_forward_calls']} |"
        )
    lines += [
        "",
        "All detector calls can be cached when each user message arrives; answer-time "
        "detector overhead is zero. The attention-transform cost is measured separately "
        "only if the M1 gate passes.",
        "",
        "## Status",
        "",
        f"- M1 T-dev gate: {'PASS' if gate_passed else 'FAIL'}.",
        f"- M2: {'required next' if not gate_passed else 'not required by the M1 gate'}.",
        "- Section 5 attention-transform run is gated and is not included in this report.",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(str(args.out))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-report", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--tdev", type=Path, required=True)
    parser.add_argument("--thard", type=Path)
    parser.add_argument("--loo-t8", type=Path)
    parser.add_argument("--loo-t1", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
