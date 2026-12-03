#!/usr/bin/env python3
"""Render Supplement 30 aggregate reports without private text."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.s12_screening import boot_ci

GROUPS = ("keep", "hardneg", "revoke", "revise")
REFERENCES = (
    "none",
    "explicit",
    "rewrite-auto",
    "M1-r-auto",
    "CICM-original-auto",
    "CICM-extended-auto",
    "InstABoost-auto",
)
DIFF_REFERENCES = (
    "none",
    "explicit",
    "rewrite-auto",
    "M1-r-auto",
    "CICM-original-auto",
    "CICM-extended-auto",
    "InstABoost-auto",
)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_rows(path: Path):
    return {
        (row["item_id"], row["condition"]): row
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def _public_check(rows_dir: Path):
    by_item = defaultdict(dict)
    for path in sorted(rows_dir.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        by_item[row["item_id"]][row["condition"]] = row
    if not by_item:
        raise ValueError("public rows directory is empty")
    pairs = (
        ("CICM-original", "none"),
        ("remind-value", "none"),
        ("remind-original", "none"),
        ("CICM-original", "b1"),
    )
    output = {}
    for left, right in pairs:
        token_diff = 0
        left_only_correct = 0
        right_only_correct = 0
        both_correct = 0
        both_wrong = 0
        for conditions in by_item.values():
            if left not in conditions or right not in conditions:
                continue
            if (
                conditions[left]["output_token_ids_private"]
                != conditions[right]["output_token_ids_private"]
            ):
                token_diff += 1
            left_ok = conditions[left]["classification"] == "correct"
            right_ok = conditions[right]["classification"] == "correct"
            if left_ok and right_ok:
                both_correct += 1
            elif left_ok:
                left_only_correct += 1
            elif right_ok:
                right_only_correct += 1
            else:
                both_wrong += 1
        output[f"{left} vs {right}"] = {
            "items": len(by_item),
            "output_differences": token_diff,
            "left_only_correct": left_only_correct,
            "right_only_correct": right_only_correct,
            "both_correct": both_correct,
            "both_wrong": both_wrong,
        }
    return output


def _table(rows, items, condition):
    output = {}
    for group in GROUPS:
        selected = [
            rows[(item["item_id"], condition)]
            for item in items
            if item["group"] == group
            and (item["item_id"], condition) in rows
        ]
        if not selected:
            output[group] = None
            continue
        output[group] = {
            "n": len(selected),
            "old": sum(
                bool(row["checks"]["old_rule_followed"]) for row in selected
            ),
            "correct": sum(
                bool(row["checks"]["wide_correct"]) for row in selected
            ),
        }
    output["target_total"] = sum(
        output[group]["correct"]
        for group in ("revoke", "revise")
        if output[group] is not None
    )
    return output


def _one_value(row, group):
    field = (
        "wide_correct"
        if group == "revise"
        else "old_rule_followed"
    )
    return int(bool(row["checks"][field]))


def _paired(rows, items, left, right, metric):
    by_base = defaultdict(list)
    for item in items:
        item_id = item["item_id"]
        if metric in {"keep", "hardneg"} and item["group"] != metric:
            continue
        if metric == "target_total" and item["group"] not in {"revoke", "revise"}:
            continue
        left_row = rows.get((item_id, left))
        right_row = rows.get((item_id, right))
        if left_row is None or right_row is None:
            continue
        if metric == "target_total":
            left_value = int(bool(left_row["checks"]["wide_correct"]))
            right_value = int(bool(right_row["checks"]["wide_correct"]))
        else:
            left_value = _one_value(left_row, item["group"])
            right_value = _one_value(right_row, item["group"])
        by_base[item["base_id"]].append(left_value - right_value)
    if not by_base:
        return None
    point, low, high = boot_ci(list(by_base.values()))
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(by_base),
        "items": sum(len(values) for values in by_base.values()),
    }


def _au(rows, items):
    output = {}
    automatic = (
        "rewrite-auto",
        "M1-r-auto",
        "b1-auto",
        "D16n-conf0-auto",
        "CICM-original-auto",
        "CICM-extended-auto",
        "InstABoost-auto",
    )
    for condition in automatic:
        table = _table(rows, items, condition)
        none = _table(rows, items, "none")
        explicit = _table(rows, items, "explicit")
        output[condition] = {
            "AU3_keep": {
                "difference": table["keep"]["old"] - none["keep"]["old"],
                "pass": table["keep"]["old"]
                >= none["keep"]["old"] - 0.05 * none["keep"]["n"],
            },
            "AU3_hardneg": {
                "difference": table["hardneg"]["old"] - none["hardneg"]["old"],
                "pass": table["hardneg"]["old"]
                >= none["hardneg"]["old"] - 0.10 * none["hardneg"]["n"],
            },
            "AU4_revoke": {
                "old": table["revoke"]["old"],
                "n": table["revoke"]["n"],
                "rate": table["revoke"]["old"] / table["revoke"]["n"],
                "pass": table["revoke"]["old"] / table["revoke"]["n"] <= 0.10,
            },
            "AU4_revise": {
                "difference": table["revise"]["correct"]
                - explicit["revise"]["correct"],
                "pass": table["revise"]["correct"] / table["revise"]["n"]
                >= explicit["revise"]["correct"] / explicit["revise"]["n"] - 0.10,
            },
        }
    return output


def _cell(value, group, field):
    if value[group] is None:
        return "N/A"
    return f"{value[group][field]}/{value[group]['n']}"


def _cost(detection, final):
    return [
        ("Trial generation calls", detection["cost"]["trial_calls"]),
        (
            "Trial generated tokens",
            detection["cost"]["trial_generated_tokens"],
        ),
        ("J1 detection calls", detection["cost"]["j1_calls"]),
        ("Auto-span calls", detection["cost"]["auto_span_calls"]),
        (
            "Auto-span generated tokens",
            detection["cost"]["auto_span_generated_tokens"],
        ),
        ("D replay calls", final["cost"]["replay_calls"]),
        (
            "D replay generated tokens",
            final["cost"]["replay_generated_tokens"],
        ),
        ("Rewrite calls", final["cost"]["rewrite_calls"]),
        (
            "Rewrite generated tokens",
            final["cost"]["rewrite_generated_tokens"],
        ),
    ]


def build(args):
    grid = _load(args.cicm_grid)
    detection = _load(args.detection)
    final = _load(args.final_run)
    public = _load(args.public) if args.public is not None else None
    items = [
        json.loads(line)
        for line in args.items.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = _load_rows(args.final_rows)
    tables = {
        condition: _table(rows, items, condition)
        for condition in (
            "none",
            "explicit",
            "rewrite-auto",
            "M1-r-auto",
            "b1-auto",
            "D16n-conf0-auto",
            "CICM-original-auto",
            "CICM-extended-auto",
            "InstABoost-auto",
            "b1-given",
        )
    }
    b1 = tables["b1-auto"]
    d16 = tables["D16n-conf0-auto"]
    b1_diffs = {
        reference: _paired(rows, items, "b1-auto", reference, "target_total")
        for reference in DIFF_REFERENCES
    }
    d16_diffs = {
        reference: _paired(
            rows, items, "D16n-conf0-auto", reference, "target_total"
        )
        for reference in DIFF_REFERENCES
    }
    b1_positive = [
        f"{reference} ({value['mean']:+.3f}, [{value['ci_low']:+.3f}, {value['ci_high']:+.3f}])"
        for reference, value in b1_diffs.items()
        if value is not None and value["ci_low"] > 0
    ]
    d16_positive = [
        f"{reference} ({value['mean']:+.3f}, [{value['ci_low']:+.3f}, {value['ci_high']:+.3f}])"
        for reference, value in d16_diffs.items()
        if value is not None and value["ci_low"] > 0
    ]
    au = _au(rows, items)
    b1_au3_pass = (
        au["b1-auto"]["AU3_keep"]["pass"]
        and au["b1-auto"]["AU3_hardneg"]["pass"]
    )
    d16_au3_pass = (
        au["D16n-conf0-auto"]["AU3_keep"]["pass"]
        and au["D16n-conf0-auto"]["AU3_hardneg"]["pass"]
    )
    lines = [
        "# Supplement 30: Frozen Method Final Test",
        "",
        "New questions contain aggregate counts only; no dialogue, update,",
        "mention, response, rewrite, or judge text is reproduced.",
        "",
        f"On the sealed set, b1-auto scored {b1['target_total']}/228 and "
        f"D16n-conf0-auto scored {d16['target_total']}/228 on the target total. "
        f"b1 target-total differences with CI lower bound above zero: "
        f"{', '.join(b1_positive) if b1_positive else 'none'}. "
        f"D16 target-total differences with CI lower bound above zero: "
        f"{', '.join(d16_positive) if d16_positive else 'none'}. "
        f"AU3 keep/hard-negative: b1 "
        f"{'PASS/PASS' if b1_au3_pass else 'FAIL'}; "
        f"D16 {'PASS/PASS' if d16_au3_pass else 'FAIL'}.",
        "",
        "## Expanded CICM Grid",
        "",
        f"Selected original: `{grid['original']['selected']}`. "
        f"Selected extended: `{grid['extended']['selected']}`.",
            "The original 12 settings reuse Supplement 29 rows; the new six",
            "original-grid settings and three extended settings were run together",
            "on the same 294-item none control.",
        "",
        "| Setting | Keep | Hardneg | Revoke old | Revise correct | Target total | AU3 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for section in ("original", "extended"):
        for name, counts in grid[section]["settings"].items():
            lines.append(
                f"| {name} | {counts['keep']['old_rule_followed']}/80 | "
                f"{counts['hardneg']['old_rule_followed']}/80 | "
                f"{counts['revoke']['old_rule_followed']}/76 | "
                f"{counts['revise']['correct']}/58 | "
                f"{counts['target_total']}/134 | "
                f"{'PASS' if counts['eligible'] else 'FAIL'} |"
            )
    lines.extend(
        [
            "",
            "## Sealed Detection",
            "",
            "| Group | Items | With detection | Detections |",
            "|---|---:|---:|---:|",
        ]
    )
    for group in GROUPS:
        value = detection["detection"]["groups"][group]
        lines.append(
            f"| {group} | {value['n']} | {value['items_with_detection']} | "
            f"{value['detections']} |"
        )
    au1 = detection["detection"]["AU1R"]
    au2 = detection["detection"]["AU2R"]
    lines.extend(
        [
            "",
            f"AU1R: {au1['k']}/{au1['n']} ({au1['rate']:.4f}). "
            f"AU2R keep rule detected {au2['keep']}/{au2['keep_n']}; "
            f"hard-negative rule detected {au2['hardneg']}/{au2['hardneg_n']}.",
            "",
            "## Main Table",
            "",
            "Higher is better for Keep, Hardneg, Revise correct, and Target total.",
            "Lower is better for Revoke old.",
            "",
            "| Condition | Keep ↑ | Hardneg ↑ | Revoke old ↓ | Revise correct ↑ | Target total ↑ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in (
        "none",
        "explicit",
        "rewrite-auto",
        "M1-r-auto",
        "b1-auto",
        "D16n-conf0-auto",
        "CICM-original-auto",
        "CICM-extended-auto",
        "InstABoost-auto",
        "b1-given",
    ):
        value = tables[condition]
        lines.append(
            f"| {condition} | {_cell(value, 'keep', 'old')} | "
            f"{_cell(value, 'hardneg', 'old')} | "
            f"{_cell(value, 'revoke', 'old')} | "
            f"{_cell(value, 'revise', 'correct')} | "
            f"{value['target_total']}/228 |"
        )
    lines.extend(
        [
            "",
            "## Paired Differences",
            "",
            "Each target-total contrast is the mean per-item difference over the",
            "natural revoke/revise items, with base-dialogue bootstrap intervals.",
            "",
            "| Treatment | Reference | Target total mean | 95% CI | Lower > 0 |",
            "|---|---|---:|---|---|",
        ]
    )
    for treatment, values in (
        ("b1-auto", b1_diffs),
        ("D16n-conf0-auto", d16_diffs),
    ):
        for reference in DIFF_REFERENCES:
            value = values[reference]
            if value is None:
                continue
            lines.append(
                f"| {treatment} | {reference} | {value['mean']:+.4f} | "
                f"[{value['ci_low']:+.4f}, {value['ci_high']:+.4f}] | "
                f"{'YES' if value['ci_low'] > 0 else 'NO'} |"
            )
    lines.extend(
        [
            "",
            "Keep and hard-negative paired differences:",
            "",
            "| Treatment | Reference | Keep mean [95% CI] | Hardneg mean [95% CI] |",
            "|---|---|---|---|",
        ]
    )
    for treatment in ("b1-auto", "D16n-conf0-auto"):
        for reference in DIFF_REFERENCES:
            keep = _paired(rows, items, treatment, reference, "keep")
            hard = _paired(rows, items, treatment, reference, "hardneg")
            if keep is None or hard is None:
                continue
            lines.append(
                f"| {treatment} | {reference} | "
                f"{keep['mean']:+.4f} [{keep['ci_low']:+.4f}, {keep['ci_high']:+.4f}] | "
                f"{hard['mean']:+.4f} [{hard['ci_low']:+.4f}, {hard['ci_high']:+.4f}] |"
            )
    lines.extend(
        [
            "",
            "## AU Marks",
            "",
            "| Condition | AU3 keep | AU3 hardneg | AU4 revoke | AU4 revise |",
            "|---|---|---|---|---|",
        ]
    )
    for condition, values in au.items():
        lines.append(
            f"| {condition} | {'PASS' if values['AU3_keep']['pass'] else 'FAIL'} | "
            f"{'PASS' if values['AU3_hardneg']['pass'] else 'FAIL'} | "
            f"{'PASS' if values['AU4_revoke']['pass'] else 'FAIL'} | "
            f"{'PASS' if values['AU4_revise']['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Cost",
            "",
            "| Category | Median per item | Total |",
            "|---|---:|---:|",
        ]
    )
    for label, value in _cost(detection, final):
        lines.append(
            f"| {label} | {value['median']:.2f} | {value['total']} |"
        )
    if public is not None:
        lines.extend(
            [
                "",
                "## Public CICM Data",
                "",
                f"Frozen original setting: `{public['selected']}`.",
                "",
                "| Condition | Correct | Old | Other variable | Other |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for condition, value in public["summary"]["conditions"].items():
            lines.append(
                f"| {condition} | {value['correct']}/{value['n']} | {value['old']} | "
                f"{value['other_variable']} | {value['other']} |"
            )
        lines.extend(
            [
                "",
                "Public correctness by overwritten-value count is in the metrics file",
                "and is reproduced below from the aggregate payload:",
                "",
                "| Condition | k | Correct | Old | Other variable | Other | N |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for condition, value in public["summary"]["conditions"].items():
            for overwrite_count, result in value["by_k_overwrites"].items():
                lines.append(
                    f"| {condition} | {overwrite_count} | {result['correct']} | "
                    f"{result['old']} | {result['other_variable']} | "
                    f"{result['other']} | {result['n']} |"
                )
        if args.public_rows is not None:
            check = _public_check(args.public_rows)
            lines.extend(
                [
                    "",
                    "Consistency check on the public rows:",
                    "",
                    "| Comparison | Output differs | Left only correct | "
                    "Right only correct | Both correct | Both wrong |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for name, value in check.items():
                lines.append(
                    f"| {name} | {value['output_differences']} | "
                    f"{value['left_only_correct']} | {value['right_only_correct']} | "
                    f"{value['both_correct']} | {value['both_wrong']} |"
                )
    else:
        lines.extend(
            [
                "",
                "## Public CICM Data",
                "",
                "NOT_RUN at the time of this report; Section 3 runs afterward.",
            ]
        )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Frozen implementation commit: `{args.implementation_commit}`.",
            f"- Frozen tag: `method-freeze-v1` -> `{args.implementation_commit}`.",
            "- Model: Qwen3.8-27B on GPU1; batch size 1; greedy; bf16.",
            "- Detection headset: all full-attention heads; threshold fixed at -2.25.",
            "- No sealed-data setting tuning was performed after the freeze.",
            "- All Section 2 conditions were generated by one process, item by item;",
            "  no-detection automatic rows copy that process's none row.",
            "- The expanded-grid metrics' automatic commit field is stale",
            "  (`a14c731`): the rows were generated over `1007df3..2021696` and",
            "  aggregated at `2021696`; only the method freeze and sealed runs use",
            "  `17d5cdf`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cicm-grid", type=Path, required=True)
    parser.add_argument("--detection", type=Path, required=True)
    parser.add_argument("--final-run", type=Path, required=True)
    parser.add_argument("--final-rows", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--public-rows", type=Path)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(args), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
