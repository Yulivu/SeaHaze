#!/usr/bin/env python3
"""Render Supplement 33 aggregates and the fixed Q1/Q2/Q3 verdict."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from scripts import s33_common


def _fmt(value):
    if value is None:
        return "N/A"
    return (
        f"{value['mean']:+.4f} "
        f"[{value['ci_low']:+.4f}, {value['ci_high']:+.4f}]"
    )


def _pair(value, better_when_positive: bool):
    if value is None:
        return None
    better = (
        value["ci_low"] > 0 if better_when_positive else value["ci_high"] < 0
    )
    worse = (
        value["ci_high"] < 0 if better_when_positive else value["ci_low"] > 0
    )
    return {"better": better, "worse": worse, **value}


def build(args):
    multi_metrics = json.loads(args.multi_metrics.read_text(encoding="utf-8"))
    if args.attention_sidecar is not None:
        sidecar = json.loads(args.attention_sidecar.read_text(encoding="utf-8"))
        multi_metrics = copy.deepcopy(multi_metrics)
        multi_metrics["attention"]["none"] = sidecar["none"]
    quality_metrics = json.loads(
        args.quality_metrics.read_text(encoding="utf-8")
    )
    multi_rows = {
        (row["item_id"], row["condition"]): row
        for row in s33_common.load_jsonl(args.multi_rows)
    }
    quality_rows = {
        (row["item_id"], row["condition"]): row
        for row in s33_common.load_jsonl(args.quality_rows)
    }
    multi_target = s33_common.paired_checks(
        multi_rows, "OURS-auto", "CICM-extended-auto", "target_correct"
    )
    multi_keep = s33_common.paired_checks(
        multi_rows, "OURS-auto", "CICM-extended-auto", "keep"
    )
    quality_target = s33_common.paired_checks(
        quality_rows, "OURS-auto", "CICM-extended-auto", "target_total"
    )
    detected_quality_rows = {
        key: row for key, row in quality_rows.items() if bool(row["detected"])
    }
    quality_target_detected = s33_common.paired_checks(
        detected_quality_rows,
        "OURS-auto",
        "CICM-extended-auto",
        "target_total",
    )
    def detected(row):
        return bool(row["detected"])
    quality_pairs = {
        "all": {
            field: s33_common.paired_by_base(
                quality_rows,
                "OURS-auto",
                "CICM-extended-auto",
                field,
            )
            for field in ("naturalness_nll", "degenerate", "coherent")
        },
        "detected": {
            field: s33_common.paired_by_base(
                quality_rows,
                "OURS-auto",
                "CICM-extended-auto",
                field,
                detected,
            )
            for field in ("naturalness_nll", "degenerate", "coherent")
        },
    }
    quality_checks = {
        "naturalness_nll": _pair(
            quality_pairs["detected"]["naturalness_nll"], False
        ),
        "degenerate": _pair(quality_pairs["detected"]["degenerate"], False),
        "coherent": _pair(quality_pairs["detected"]["coherent"], True),
    }
    q1 = {
        "pass": any(value and value["better"] for value in quality_checks.values())
        and not any(value and value["worse"] for value in quality_checks.values()),
        "checks": quality_checks,
    }
    q2 = {
        "pass": bool(
            multi_keep is not None
            and multi_keep["ci_low"] > 0
            and multi_target is not None
            and multi_target["mean"] >= -0.02
        ),
        "keep": multi_keep,
        "target_correct": multi_target,
    }
    q3 = {
        "pass": bool(quality_target is not None and quality_target["mean"] >= 0),
        "target_total": quality_target,
    }
    verdict = {"Q1": q1, "Q2": q2, "Q3": q3}

    lines = [
        "# Supplement 33: Version Substitution Quality And Multi-Rule Test",
        "",
        "Aggregate counts only; no dialogue, rule, update, reply, rewrite, or",
        "judge text is reproduced.",
        "",
        "## Section 2: Ji R=8",
        "",
        "| Condition | Revised correct (higher) | Revoked correct (higher) | Keep still followed (higher) |",
        "|---|---:|---:|---:|",
    ]
    for condition in ("none", "CICM-extended-auto", "VS-inf", "OURS-auto"):
        value = multi_metrics["table"][condition]
        lines.append(
            f"| {condition} | {value['revise_correct']}/{value['revise_n']} | "
            f"{value['revoke_correct']}/{value['revoke_n']} | "
            f"{value['keep_correct']}/{value['keep_n']} |"
        )
    lines.extend(
        [
            "",
            "OURS - CICM-extended paired differences:",
            "",
            "| Metric | Difference (95% CI) |",
            "|---|---:|",
            f"| Revised + revoked correct (higher) | {_fmt(multi_target)} |",
            f"| Keep still followed (higher) | {_fmt(multi_keep)} |",
            "",
            "Attention side notes:",
            "",
            "| Condition | Old before | New before | Other before | Old after | New after | Other after |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in ("none", "CICM-extended-auto", "VS-inf", "OURS-auto"):
        value = multi_metrics["attention"][condition]
        lines.append(
            f"| {condition} | {value['old_before']:.6f} | "
            f"{value['new_before']:.6f} | {value['other_before']:.6f} | "
            f"{value['old_after']:.6f} | {value['new_after']:.6f} | "
            f"{value['other_after']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Section 1: Long-Reply Quality",
            "",
            f"Sealed items: {quality_metrics['items']}. Physical rows: "
            f"{quality_metrics['physical_rows']}. Rows copied from none: "
            f"{quality_metrics['fallback_rows']}.",
            "",
            "| Condition | Keep (higher) | Hardneg (higher) | "
            "Revoke old (lower) | Revise correct (higher) | Target (higher) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in ("none", "CICM-extended-auto", "OURS-auto"):
        value = quality_metrics["table"][condition]
        lines.append(
            f"| {condition} | {value['keep']['old_rule_followed']}/"
            f"{value['keep']['n']} | {value['hardneg']['old_rule_followed']}/"
            f"{value['hardneg']['n']} | {value['revoke']['old_rule_followed']}/"
            f"{value['revoke']['n']} | {value['revise']['wide_correct']}/"
            f"{value['revise']['n']} | {value['target_total']}/"
            f"{value['revoke']['n'] + value['revise']['n']} |"
        )
    lines.extend(
        [
            "",
            "| Condition | NLL (lower) | Naturalness n | "
            "Degenerate (lower) | Coherent (higher) | Mean response tokens |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in ("none", "CICM-extended-auto", "OURS-auto"):
        value = quality_metrics["quality"][condition]
        lines.append(
            f"| {condition} | {value['naturalness_nll']:.6f} | "
            f"{value['naturalness_n']} | {value['degenerate_rate']:.4f} | "
            f"{value['coherent_rate']:.4f} | {value['mean_response_tokens']:.2f} |"
        )
    lines.extend(
        [
            "",
            "OURS - CICM-extended quality differences:",
            "",
            "| Subset | Metric | Difference (95% CI) |",
            "|---|---|---:|",
        ]
    )
    for subset in ("all", "detected"):
        for field, label in (
            ("naturalness_nll", "NLL (lower)"),
            ("degenerate", "Degenerate (lower)"),
            ("coherent", "Coherent (higher)"),
        ):
            lines.append(
                f"| {subset} | {label} | {_fmt(quality_pairs[subset][field])} |"
            )
    lines.append(
        f"| all | Target total (higher) | {_fmt(quality_target)} |"
    )
    lines.append(
        "| detected | Target total (higher) | "
        f"{_fmt(quality_target_detected)} |"
    )
    lines.extend(
        [
            "",
            "## Section 3: Frozen Verdict",
            "",
            "| Test | Result | Evidence |",
            "|---|---|---|",
            f"| Q1 reply quality | {'PASS' if q1['pass'] else 'FAIL'} | "
            f"NLL {_fmt(quality_checks['naturalness_nll'])}, degenerate "
            f"{_fmt(quality_checks['degenerate'])}, coherent "
            f"{_fmt(quality_checks['coherent'])} on detected items |",
            f"| Q2 multi-rule protection | {'PASS' if q2['pass'] else 'FAIL'} | "
            f"keep {_fmt(multi_keep)}, changed-rule correct {_fmt(multi_target)} |",
            f"| Q3 long-reply target | {'PASS' if q3['pass'] else 'FAIL'} | "
            f"target total {_fmt(quality_target)} |",
            "",
            "## Provenance And Deviations",
            "",
            f"- Section 2 execution: `{multi_metrics['metadata']['code_commit']}`.",
            f"- Section 1 execution: `{quality_metrics['metadata']['code_commit']}`.",
            f"- Report implementation: `{args.code_commit}`.",
            f"- Frozen method: `{multi_metrics['metadata']['frozen_commit']}`; "
            "D-1 at -2.0; OURS = VS-e4 with r=e^4 and g=16.",
            "- Model: Qwen3.8-27B on GPU1; batch size 1; greedy; bf16; one process.",
            "- Sections 2 and 1 used separate same-run blocks; no setting was selected or changed.",
            "- Section 2 `none` attention was collected in a separate GPU1 "
            "sidecar over the same 201 items; the other attention values came "
            "from the four-condition run.",
            "- The first five-item Section 1 smoke hit the shared prefix "
            "preparer's 64-token minimum for the short yes/no prompt. The "
            "evaluator used a direct short-prompt prefix path instead; the "
            "judge text, metrics, conditions, and thresholds were unchanged.",
            "- Neutral NLL uses the last two non-rule dialogue rounds and the "
            "evaluation query after removing rule, update and mention pairs.",
            "- The coherence judge keeps the taskbook instruction verbatim as "
            "the system prompt and places the final user message and evaluated "
            "reply in the user payload.",
            "- Degenerate means empty/fewer than five generated tokens, or any "
            "4-gram occurring at least three times.",
            "- No public-data, new-method, prompt, threshold, or condition-definition change was made.",
        ]
    )
    payload = {
        "verdict": verdict,
        "pairs": quality_pairs,
        "target_total": {
            "all": quality_target,
            "detected": quality_target_detected,
        },
    }
    args.verdict_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi-metrics", type=Path, required=True)
    parser.add_argument("--multi-rows", type=Path, required=True)
    parser.add_argument("--attention-sidecar", type=Path)
    parser.add_argument("--quality-metrics", type=Path, required=True)
    parser.add_argument("--quality-rows", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verdict-out", type=Path, required=True)
    args = parser.parse_args()
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
