#!/usr/bin/env python3
"""Render Supplement 31 aggregate tables and the frozen S1/S2 verdict."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.s12_screening import boot_ci

GROUPS = ("keep", "hardneg", "revoke", "revise")
MAIN_CONDITIONS = (
    "none",
    "explicit",
    "rewrite-auto",
    "M1-r-auto",
    "CICM-original-auto",
    "CICM-extended-auto",
    "InstABoost-auto",
    "VS-inf-auto",
    "OURS-auto",
    "OURS-given",
)
PUBLISHED = ("CICM-original-auto", "InstABoost-auto", "rewrite-auto")
NEARBY = ("CICM-extended-auto", "M1-r-auto", "VS-inf-auto")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path):
    return {
        (row["item_id"], row["condition"]): row
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def _items(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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
    output["target_total"] = (
        (output["revoke"]["correct"] if output["revoke"] else 0)
        + (output["revise"]["correct"] if output["revise"] else 0)
    )
    return output


def _value(row, group, metric="primary"):
    if metric == "target_total":
        field = "wide_correct"
    else:
        field = "wide_correct" if group == "revise" else "old_rule_followed"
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
        by_base[item["base_id"]].append(
            _value(left_row, item["group"], metric)
            - _value(right_row, item["group"], metric)
        )
    if not by_base:
        return None
    point, low, high = boot_ci(list(by_base.values()))
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(by_base),
    }


def _verdict(rows, items, ours):
    s1 = {}
    for reference in PUBLISHED:
        value = _paired(rows, items, ours, reference, "target_total")
        s1[reference] = {
            "difference": value,
            "pass": value is not None and value["ci_low"] > 0,
        }
    s2 = {}
    for reference in NEARBY:
        target = _paired(rows, items, ours, reference, "target_total")
        keep = _paired(rows, items, ours, reference, "keep")
        hard = _paired(rows, items, ours, reference, "hardneg")
        s2[reference] = {
            "target_total": target,
            "keep": keep,
            "hardneg": hard,
            "pass": bool(
                target is not None
                and target["mean"] >= 0
                and keep is not None
                and keep["mean"] >= -0.02
                and hard is not None
                and hard["mean"] >= -0.02
            ),
        }
    s1_pass = all(value["pass"] for value in s1.values())
    s2_pass = all(value["pass"] for value in s2.values())
    if s1_pass and s2_pass:
        text = "确认最强"
    elif s1_pass:
        failed = [name for name, value in s2.items() if not value["pass"]]
        text = "胜过已发表的方法，但在 " + "、".join(failed) + " 上不如"
    else:
        failed = [name for name, value in s1.items() if not value["pass"]]
        text = "没有确认最强；差在 " + "、".join(failed)
    return {"S1": s1, "S2": s2, "verdict": text}


def _fmt(value):
    if value is None:
        return "N/A"
    return (
        f"{value['mean']:+.4f} "
        f"[{value['ci_low']:+.4f}, {value['ci_high']:+.4f}]"
    )


def _cell(value, group, field):
    if not value[group]:
        return "N/A"
    return f"{value[group][field]}/{value[group]['n']}"


def build(args):
    selection = _load(args.selection)
    detection = _load(args.detection)
    final = _load(args.final_run)
    items = _items(args.items)
    rows = _rows(args.final_rows)
    tables = {
        condition: _table(rows, items, condition)
        for condition in MAIN_CONDITIONS
    }
    verdict = _verdict(rows, items, "OURS-auto")
    lines = [
        "# Supplement 31: Version Substitution, Frozen Final Test",
        "",
        "Aggregate counts only; no dialogue, update, mention, response,",
        "rewrite, or judge text is reproduced.",
        "",
        "## Section 3: Version-Substitution Selection",
        "",
        f"OURS: `{selection['selection']['selected']}`. "
        f"Detection `{selection['detection']['method']}` at threshold "
        f"{selection['detection']['threshold']}. "
        f"Sealed detection AU1R {detection['detection']['AU1R']['k']}/"
        f"{detection['detection']['AU1R']['n']}.",
        "",
        "| Setting | Keep | Hardneg | Revoke old | Revise correct | Target | AU3 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, counts in list(selection["round1"]["settings"].items()) + list(
        selection["round2"].items()
    ):
        lines.append(
            f"| {name} | {counts['keep']['old_rule_followed']}/"
            f"{counts['keep']['n']} | "
            f"{counts['hardneg']['old_rule_followed']}/{counts['hardneg']['n']} | "
            f"{counts['revoke']['old_rule_followed']}/{counts['revoke']['n']} | "
            f"{counts['revise']['correct']}/{counts['revise']['n']} | "
            f"{counts['target_total']}/{counts['revoke']['n'] + counts['revise']['n']} | "
            f"{'PASS' if counts.get('eligible') else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "Selection paired contrasts (target total, per base dialogue):",
            "",
            "| Contrast | Target total |",
            "|---|---|",
        ]
    )
    for reference in ("CICM-extended-auto", "VS-inf"):
        value = _paired(
            rows, items, "OURS-auto", reference, "target_total"
        )
        lines.append(f"| OURS - {reference} | {_fmt(value)} |")
    lines.extend(
        [
            "",
            "Attention side notes (mean over layers, heads and answer rows):",
            "",
            "| Condition | Old before | New before | Other before | Old after | New after | Other after |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for condition, value in selection.get("attention", {}).items():
        lines.append(
            f"| {condition} | {value['old_before']:.6f} | "
            f"{value['new_before']:.6f} | {value['other_before']:.6f} | "
            f"{value['old_after']:.6f} | {value['new_after']:.6f} | "
            f"{value['other_after']:.6f} |"
        )
    dev1 = _load(args.dev1) if args.dev1 is not None else None
    if dev1 is not None:
        lines.extend(
            [
                "",
                "Development set one addendum (report only, not used for selection):",
                "",
                f"OURS {dev1['ours']['target_total']} versus none "
                f"{dev1['none']['target_total']} target total; "
                f"keep {dev1['ours']['keep']['old_rule_followed']} vs "
                f"{dev1['none']['keep']['old_rule_followed']}, "
                f"hardneg {dev1['ours']['hardneg']['old_rule_followed']} vs "
                f"{dev1['none']['hardneg']['old_rule_followed']}.",
            ]
        )
    lines.extend(
        [
            "",
            "## Section 6: Sealed Final Test",
            "",
            f"Sealed items: {final['items']}. Physical rows: "
            f"{final['physical_rows']}. Rows copied from none: "
            f"{final['fallback_rows']}.",
            "",
            "| Condition | Keep ↑ | Hardneg ↑ | Revoke old ↓ | Revise correct ↑ | Target ↑ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in MAIN_CONDITIONS:
        value = tables[condition]
        lines.append(
            f"| {condition} | {_cell(value, 'keep', 'old')} | "
            f"{_cell(value, 'hardneg', 'old')} | "
            f"{_cell(value, 'revoke', 'old')} | "
            f"{_cell(value, 'revise', 'correct')} | "
            f"{value['target_total']}/"
            f"{(value['revoke']['n'] if value['revoke'] else 0) + (value['revise']['n'] if value['revise'] else 0)} |"
        )
    lines.extend(
        [
            "",
            "OURS paired differences against each automatic condition:",
            "",
            "| Reference | Target total | Keep | Hardneg |",
            "|---|---|---|---|",
        ]
    )
    for reference in MAIN_CONDITIONS:
        if reference in {"none", "OURS-auto", "OURS-given"}:
            continue
        lines.append(
            f"| {reference} | "
            f"{_fmt(_paired(rows, items, 'OURS-auto', reference, 'target_total'))} | "
            f"{_fmt(_paired(rows, items, 'OURS-auto', reference, 'keep'))} | "
            f"{_fmt(_paired(rows, items, 'OURS-auto', reference, 'hardneg'))} |"
        )
    lines.extend(
        [
            "",
            "Attention side notes:",
            "",
            "| Condition | Old before | New before | Other before | Old after | New after | Other after |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for condition, value in final.get("attention", {}).items():
        lines.append(
            f"| {condition} | {value['old_before']:.6f} | "
            f"{value['new_before']:.6f} | {value['other_before']:.6f} | "
            f"{value['old_after']:.6f} | {value['new_after']:.6f} | "
            f"{value['other_after']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Section 7: Frozen Verdict",
            "",
            f"**{verdict['verdict']}**",
            "",
            "| Test | Reference | Target total | Pass |",
            "|---|---|---|---|",
        ]
    )
    for name, value in verdict["S1"].items():
        lines.append(
            f"| S1 | {name} | {_fmt(value['difference'])} | "
            f"{'PASS' if value['pass'] else 'FAIL'} |"
        )
    for name, value in verdict["S2"].items():
        lines.append(
            f"| S2 | {name} | {_fmt(value['target_total'])} | "
            f"{'PASS' if value['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Frozen commit: `{args.implementation_commit}`.",
            "- Model: Qwen3.8-27B on GPU1; batch size 1; greedy; bf16.",
            "- No setting was changed after the sealed run began.",
        ]
    )
    public = _load(args.public) if args.public is not None else None
    if public is not None:
        lines.extend(
            [
                "",
                "## Section 4: Public Data With Equal Information",
                "",
                "| Condition | Correct | Old | Other variable | Other |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for condition, value in public["summary"].items():
            total = value["total"]
            lines.append(
                f"| {condition} | {total.get('correct', 0)}/{total['n']} | "
                f"{total.get('old', 0)} | "
                f"{total.get('other-variable', 0)} | "
                f"{total.get('other', 0)} |"
            )
        lines.extend(
            [
                "",
                "| Condition | k | Correct | N |",
                "|---|---:|---:|---:|",
            ]
        )
        for condition, value in public["summary"].items():
            for overwrite_count, counts in value["by_k"].items():
                lines.append(
                    f"| {condition} | {overwrite_count} | "
                    f"{counts.get('correct', 0)} | {counts['n']} |"
                )
        for deviation in public.get("deviations", []):
            lines.append(f"- Public-data deviation: {deviation}")
    else:
        lines.extend(
            [
                "",
                "## Section 4: Public Data With Equal Information",
                "",
                "NOT_RUN at the time of this report.",
            ]
        )
    lines.append("")
    return "\n".join(lines), verdict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--detection", type=Path, required=True)
    parser.add_argument("--final-run", type=Path, required=True)
    parser.add_argument("--final-rows", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--dev1", type=Path)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verdict-out", type=Path)
    args = parser.parse_args()
    text, verdict = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    if args.verdict_out is not None:
        args.verdict_out.write_text(
            json.dumps(verdict, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
