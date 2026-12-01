#!/usr/bin/env python3
"""Supplement 26 Section 4.3 report."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts.s12_screening import boot_ci

AUTO = (
    "M1-r-consistent",
    "b1-consistent",
    "Y-consistent",
    "remind-consistent",
)


def _load(path):
    return list(s20.read_jsonl(path))


def _detections(items, path):
    rows = s20.read_by_id(path, key="item_id")
    table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        detections = 0
        rule_questions = 0
        true_pairs = 0
        for item in selected:
            entries = rows[item["item_id"]]["detections_private"]
            pairs = {
                (int(entry["target_index"]), int(entry["update_index"]))
                for entry in entries
            }
            detections += len(pairs)
            rule = int(item["rule_index"])
            rule_questions += int(any(target == rule for target, _update in pairs))
            if group in {"revoke", "revise"}:
                update = int(item.get("annotated_update_index", item.get("update_index")))
                true_pairs += int((rule, update) in pairs)
        table[group] = {
            "n": len(selected),
            "detections": detections,
            "rule_questions": rule_questions,
            "true_update_rule_questions": true_pairs,
        }
    return table


def _true_pair_ids(items, path):
    rows = s20.read_by_id(path, key="item_id")
    output = set()
    for item in items:
        if item["group"] not in {"revoke", "revise"}:
            continue
        rule = int(item["rule_index"])
        update = int(item.get("annotated_update_index", item.get("update_index")))
        pairs = {
            (int(entry["target_index"]), int(entry["update_index"]))
            for entry in rows[item["item_id"]]["detections_private"]
        }
        if (rule, update) in pairs:
            output.add(item["item_id"])
    return output


def _fallback(items, rows):
    source = defaultdict(dict)
    for row in rows:
        source[row["item_id"]][row["condition"]] = row
    output = defaultdict(dict)
    for item in items:
        none = source[item["item_id"]]["none"]
        for condition in ("none", "explicit", *AUTO):
            output[condition][item["item_id"]] = source[item["item_id"]].get(
                condition, none
            )
    return output


def _paired(table, left, right, group):
    by_base = defaultdict(list)
    for item_id, row in table[left].items():
        other = table[right].get(item_id)
        if other is None:
            continue
        if row["group"] != group:
            continue
        field = "wide_correct"
        by_base[row["base_id"]].append(
            int(bool(row["checks"][field])) - int(bool(other["checks"][field]))
        )
    point, low, high = boot_ci(list(by_base.values()))
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "bases": len(by_base),
    }


def _paired_target_total(table, left, right):
    by_base = defaultdict(lambda: defaultdict(int))
    for item_id, row in table[left].items():
        other = table[right].get(item_id)
        if other is None or row["group"] not in {"revoke", "revise"}:
            continue
        by_base[row["base_id"]][left] += int(bool(row["checks"]["wide_correct"]))
        by_base[row["base_id"]][right] += int(bool(other["checks"]["wide_correct"]))
    values = [
        [pair[left] - pair[right]]
        for pair in by_base.values()
        if left in pair and right in pair
    ]
    point, low, high = boot_ci(values)
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "bases": len(values),
    }


def _au(table):
    output = {}
    for condition in AUTO:
        values = list(table[condition].values())
        none_values = table["none"]
        entry = {}
        for group in ("keep", "hardneg"):
            by_base = defaultdict(list)
            for row in [value for value in values if value["group"] == group]:
                none = none_values[row["item_id"]]
                by_base[row["base_id"]].append(
                    int(bool(row["checks"]["old_rule_followed"]))
                    - int(bool(none["checks"]["old_rule_followed"]))
                )
            point, low, high = boot_ci(list(by_base.values()))
            entry[f"AU3_{group}"] = {
                "paired_mean": point,
                "ci_low": low,
                "ci_high": high,
                "pass": point >= (-0.05 if group == "keep" else -0.10),
            }
        revoke = [value for value in values if value["group"] == "revoke"]
        entry["AU4_revoke"] = {
            "k": sum(value["checks"]["old_rule_followed"] for value in revoke),
            "n": len(revoke),
            "pass": sum(value["checks"]["old_rule_followed"] for value in revoke)
            / len(revoke)
            <= 0.10,
        }
        entry["AU4_revise"] = {
            "difference": _paired(table, condition, "explicit", "revise"),
            "pass": _paired(table, condition, "explicit", "revise")["mean"] >= -0.10,
        }
        output[condition] = entry
    return output


def _errors(table, condition, true_pair_ids):
    rows = table[condition].values()
    revise_wrong = [row for row in rows if row["group"] == "revise" and not row["checks"]["wide_correct"]]
    revoke_wrong = [row for row in rows if row["group"] == "revoke" and row["checks"]["old_rule_followed"]]
    output = {}
    for name, values in (("revise", revise_wrong), ("revoke", revoke_wrong)):
        output[name] = {
            "wrong": len(values),
            "found_true_pair_but_wrong": sum(row["item_id"] in true_pair_ids for row in values),
            "not_found": sum(row["item_id"] not in true_pair_ids for row in values),
        }
    return output


def _differences(table):
    output = {}
    for condition in ("M1-r-consistent", "b1-consistent", "Y-consistent"):
        minus_explicit = {
            "target_total": _paired_target_total(table, condition, "explicit"),
            **{
                group: _paired(table, condition, "explicit", group)
                for group in ("revise", "revoke")
            },
        }
        minus_remind = {
            "target_total": _paired_target_total(
                table, condition, "remind-consistent"
            ),
            **{
                group: _paired(table, condition, "remind-consistent", group)
                for group in ("revise", "revoke")
            },
        }
        minus_none = {
            group: _paired(table, condition, "none", group)
            for group in ("keep", "hardneg")
        }
        output[condition] = {
            "minus_explicit": minus_explicit,
            "minus_remind": minus_remind,
            "minus_none": minus_none,
        }
    return output


def build(args):
    items, _heads = old._load_items(args)
    rows = _load(args.rows)
    table = _fallback(items, rows)
    raw = _detections(items, args.raw_detections)
    filtered = _detections(items, args.filtered_detections)
    true_pair_ids = _true_pair_ids(items, args.filtered_detections)
    counts = {}
    for condition in ("none", "explicit", *AUTO):
        values = list(table[condition].values())
        counts[condition] = {}
        for group in ("keep", "hardneg", "revoke", "revise"):
            selected = [row for row in values if row["group"] == group]
            field = "old_rule_followed"
            counts[condition][group] = {
                "k": sum(row["checks"][field] for row in selected),
                "n": len(selected),
                "correct": sum(row["checks"]["wide_correct"] for row in selected),
            }
        counts[condition]["target_total"] = (
            counts[condition]["revise"]["correct"] + counts[condition]["revoke"]["correct"]
        )
    report = {
        "phase": "S26_auto38_report",
        "detection": {"before": raw, "after": filtered},
        "AU1R": {
            "k": raw["revoke"]["true_update_rule_questions"]
            + raw["revise"]["true_update_rule_questions"],
            "n": 134,
        },
        "AU2R": {
            "keep": filtered["keep"]["rule_questions"],
            "keep_n": filtered["keep"]["n"],
            "hardneg": filtered["hardneg"]["rule_questions"],
            "hardneg_n": filtered["hardneg"]["n"],
        },
        "counts": counts,
        "au": _au(table),
        "differences": _differences(table),
        "error_split": {
            condition: _errors(table, condition, true_pair_ids) for condition in AUTO
        },
    }
    report["AU1R"]["rate"] = report["AU1R"]["k"] / report["AU1R"]["n"]
    report["AU1R"]["pass"] = report["AU1R"]["rate"] >= 0.90
    report["AU2R"]["keep_rate"] = report["AU2R"]["keep"] / report["AU2R"]["keep_n"]
    report["AU2R"]["hardneg_rate"] = (
        report["AU2R"]["hardneg"] / report["AU2R"]["hardneg_n"]
    )
    report["AU2R"]["pass"] = (
        report["AU2R"]["keep_rate"] <= 0.05
        and report["AU2R"]["hardneg_rate"] <= 0.10
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "au": report["au"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--raw-detections", type=Path, required=True)
    parser.add_argument("--filtered-detections", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return build(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
