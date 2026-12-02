#!/usr/bin/env python3
"""Render Supplement 29 aggregate results without private text."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

GROUPS = ("keep", "hardneg", "revoke", "revise")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _row(name: str, counts: dict, run: str) -> str:
    return (
        f"| {name} | {counts['keep']['old_rule_followed']}/{counts['keep']['n']} | "
        f"{counts['hardneg']['old_rule_followed']}/{counts['hardneg']['n']} | "
        f"{counts['revoke']['old_rule_followed']}/{counts['revoke']['n']} | "
        f"{counts['revise']['correct']}/{counts['revise']['n']} | "
        f"{counts['target_total']}/134 | {run} |"
    )


def _settings_table(settings: dict) -> list[str]:
    lines = [
        "| Setting | Keep | Hardneg | Revoke old | Revise correct | Target total | AU3 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, counts in settings.items():
        eligible = counts.get("eligible")
        lines.append(
            f"| {name} | {counts['keep']['old_rule_followed']}/{counts['keep']['n']} | "
            f"{counts['hardneg']['old_rule_followed']}/{counts['hardneg']['n']} | "
            f"{counts['revoke']['old_rule_followed']}/{counts['revoke']['n']} | "
            f"{counts['revise']['correct']}/{counts['revise']['n']} | "
            f"{counts['target_total']}/134 | "
            f"{'PASS' if eligible else 'FAIL'} |"
        )
    return lines


def _failure_reasons(path: Path, kind: str) -> dict[str, int]:
    reasons = Counter()
    for row in s20_read_rows(path):
        if row.get("retained"):
            continue
        valid = any(
            attempt.get("valid", False)
            for attempt in row.get("attempts_private", [])
        )
        ack = bool(
            row.get("assistant_ack_private")
            if kind == "natural"
            else row.get("assistant_reply_private")
        )
        if not valid:
            reasons["no_valid_generation"] += 1
        elif not ack:
            reasons["ack_failed"] += 1
        else:
            reasons["other"] += 1
    return dict(reasons)


def s20_read_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _row_count(path: Path) -> int:
    return len(list(path.glob("*.json")))


def build(args) -> str:
    selection = _load(args.selection)
    generation = _load(args.generation)
    items = _load(args.items_manifest)
    variance = _load(args.variance)
    confident = _load(args.confident)
    cicm = _load(args.cicm)
    cicm_heads = _load(args.cicm_heads)
    insta = _load(args.instaboost)
    s27 = _load(args.s27)
    row_counts = {
        "none": _row_count(args.none_rows_dir),
        "confident": _row_count(args.confident_rows_dir),
        "variance": _row_count(args.variance_rows_dir),
        "instaboost": _row_count(args.instaboost_rows_dir),
        "cicm": _row_count(args.cicm_rows_dir),
    }
    lines = [
        "# Supplement 29 Part 1: Method Preparation",
        "",
        "Date: 2026-12-02",
        "",
        "This report contains aggregate counts and selected settings only. No",
        "dialogue, natural update, hard-negative mention, response, or judge",
        "text is reproduced.",
        "",
        "## New Sealed Questions",
        "",
        f"Raw PIPPA records: {selection['eligibility']['raw_records']}. "
        f"Eligible after all thresholds: {selection['eligibility']['eligible']}. "
        f"Previously used source indices excluded: {selection['excluded_source_indices']}. "
        f"Eligible unused records: {selection['eligibility']['eligible_unused']}.",
        "",
        f"Selected {selection['selected_records']} records with seed {selection['seed']}: "
        f"keep/hardneg/revoke/revise = "
        f"{selection['group_counts']['keep']}/{selection['group_counts']['hardneg']}/"
        f"{selection['group_counts']['revoke']}/{selection['group_counts']['revise']}.",
        "",
        f"Natural updates retained {generation['retained']['natural']}/120; "
        f"hard-negative mentions retained {generation['retained']['hardneg']}/60.",
        f"Failed reasons: natural {_failure_reasons(args.natural_rows, 'natural')}, "
        f"hardneg {_failure_reasons(args.hard_rows, 'hard')}.",
        f"Sealed items: {items['items']} from {items['retained_total']} retained segments.",
        "Method runs on this sealed set: none.",
        "",
        "## Natural Variance",
        "",
        "The repeat process uses no shared prefix. Exact checks and the primary",
        "correctness flag are compared with stored Supplement 27C rows.",
        "",
        "| Condition | Group | Exact same | Primary same |",
        "|---|---|---:|---:|",
    ]
    for condition, result in variance["comparison"].items():
        for group in GROUPS:
            exact = result["exact_checks"][group]
            primary = result["primary_correct"][group]
            lines.append(
                f"| {condition} | {group} | "
                f"{exact['same']}/{exact['n']} | {primary['same']}/{primary['n']} |"
            )
    for condition in ("none", "b1-auto"):
        result = variance["comparison"][condition]
        lines.extend(
            [
                "",
                f"{condition} repeat-minus-27C count differences:",
                f"keep {result['count_difference_repeat_minus_27C']['keep']:+d}, "
                f"hardneg {result['count_difference_repeat_minus_27C']['hardneg']:+d}, "
                f"target total {result['target_total_difference']:+d}.",
            ]
        )

    lines.extend(
        [
            "",
            "## Confidence-Gated D16n",
            "",
            f"Selected: `{confident['selection']['selected']}`.",
            f"Actual conditions: {', '.join(confident['metadata']['actual_conditions'])}.",
            "",
            *_settings_table(confident["selection"]["settings"]),
            "",
            "## CICM",
            "",
            f"Positive-gradient heads: {cicm['positive_heads']}. "
            f"Selected: `{cicm['selection']['selected']}`.",
            f"Discovery examples used: {cicm_heads['discovery']['discovery_used']}; "
            f"equal-first-token skips: {cicm_heads['discovery']['skipped_equal_tokens']}. "
            f"Actual conditions: {len(cicm['metadata']['conditions'])} settings.",
            "",
            *_settings_table(cicm["selection"]["settings"]),
            "",
            "Adaptation: the paper's single current/stale value is mapped to the",
            "detected update span and the selected action span.",
            "The two-prompt efficient-cache gradient check failed because Qwen's",
            "linear-attention backward was unavailable, so head selection used the",
            "full-prompt checkpointed fallback. Attention dropout is zero.",
            "",
            "## InstABoost",
            "",
            f"Selected: `{insta['selection']['selected']}`.",
            f"Actual conditions: {len(insta['metadata']['conditions'])} settings.",
            "",
            *_settings_table(insta["selection"]["settings"]),
            "",
            "Deviation: settings use the frozen AU3 keep/hard-negative lines instead",
            "of the paper's model-scored fluency screen.",
            "",
            "## Final Aggregate Table",
            "",
            "| Condition | Keep | Hardneg | Revoke old | Revise correct | Target total | Run |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for name in ("none", "explicit", "M1-r-auto", "b1-auto", "D16n-auto", "rewrite-auto"):
        lines.append(_row(name, s27["counts"][name], "27C"))

    conf_name = confident["selection"]["selected"]
    if conf_name != "b1-auto":
        lines.append(
            _row(
                conf_name,
                confident["selection"]["settings"][conf_name],
                "S29 confidence run",
            )
        )
    cicm_name = cicm["selection"]["selected"]
    insta_name = insta["selection"]["selected"]
    lines.append(
        _row(
            cicm_name,
            cicm["selection"]["settings"][cicm_name],
            "S29 CICM stage",
        )
    )
    lines.append(
        _row(
            insta_name,
            insta["selection"]["settings"][insta_name],
            "S29 InstABoost stage",
        )
    )
    lines.extend(
        [
            "",
            "27C rows are mutually paired in one run. S29 confidence rows are a",
            "separate run. CICM and InstABoost read the same stored S29 `none`",
            "rows, but their condition rows were produced in separate process",
            "stages, so CICM-versus-InstABoost is not a same-process paired",
            "comparison. Each method's counts are reported against the shared",
            "stored control without claiming a cross-method paired effect.",
            "",
            "## Run Accounting",
            "",
            "| Item | Physical rows | Logical rows |",
            "|---|---:|---:|",
            f"| S29 none | {row_counts['none']} | 294 |",
            f"| InstABoost | {row_counts['instaboost']} | {insta['metadata']['rows']} |",
            f"| CICM | {row_counts['cicm']} | {cicm['metadata']['rows']} |",
            f"| Confidence run | {row_counts['confident']} | {confident['metadata']['rows']} |",
            f"| Natural variance | {row_counts['variance']} | {variance['metadata']['rows']} |",
            "",
            "InstABoost and CICM logical rows include no-detection fallback rows",
            "that copy the corresponding no method run without a new forward pass.",
            "",
            "## Provenance And Deviations",
            "",
            f"- CICM implementation commit: `{args.implementation_commit}`.",
            "- Remote recorded model runner: Qwen3.8-27B, GPU1, batch 1, greedy, bf16.",
            "- The remote checkout HEAD was stale at `a14c731`; the CICM metric",
            "  file's automatic `code_commit` field therefore records `a14c731`.",
            "  Actual CICM files were synchronized from the commit above.",
            "- CICM used full-prompt gradient checkpointing after the low-memory",
            "  cache path failed its required equivalence test. The checkpoint",
            "  replay temporarily sets training mode for the gradient forward and",
            "  restores evaluation mode before generation; configured dropout is zero.",
            "- CICM uses one ordinary prefix cache per item and copies it for each",
            "  condition. The path is numerically equivalent but changes cache reuse.",
            "- InstABoost and CICM ran in separate processes while sharing stored",
            "  S29 `none` rows.",
            "- New-data generation runner: vLLM, GPU memory utilization 0.65.",
            "- The prior S22 final sample contained 162 retained dialogues; the",
            "  all-file scan found 347 previously used source indices.",
            "- Source histories containing either common trigger or neutral reply",
            "  were excluded during construction; counts are in the selection manifest.",
            "- One failed empty item-assembly attempt remains preserved under",
            "  `newdata-generation-v1`; valid sealed items are under `newdata-sealed-v1`.",
            "- The source PIPPA histories can contain pre-existing same-role",
            "  adjacencies and were not rewritten.",
            "- The first CICM discovery attempt exposed two implementation issues:",
            "  eager checkpointing during logit capture invalidated the split cache,",
            "  and capture mutated the shared cache. Both were fixed before any CICM",
            "  condition row was written. The 37-item gradient checkpoint was",
            "  completed once and reused; no discovery item was rerun after the fix.",
            "",
            "## Status Boundary",
            "",
            "This is method-preparation work. The sealed questions are not run until",
            "method freeze and the next taskbook.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--natural-rows", type=Path, required=True)
    parser.add_argument("--hard-rows", type=Path, required=True)
    parser.add_argument("--items-manifest", type=Path, required=True)
    parser.add_argument("--variance", type=Path, required=True)
    parser.add_argument("--confident", type=Path, required=True)
    parser.add_argument("--cicm", type=Path, required=True)
    parser.add_argument("--cicm-heads", type=Path, required=True)
    parser.add_argument("--instaboost", type=Path, required=True)
    parser.add_argument("--s27", type=Path, required=True)
    parser.add_argument("--none-rows-dir", type=Path, required=True)
    parser.add_argument("--confident-rows-dir", type=Path, required=True)
    parser.add_argument("--variance-rows-dir", type=Path, required=True)
    parser.add_argument("--cicm-rows-dir", type=Path, required=True)
    parser.add_argument("--instaboost-rows-dir", type=Path, required=True)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(args), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
