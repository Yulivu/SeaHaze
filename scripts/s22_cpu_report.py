#!/usr/bin/env python3
"""Build the Supplement 22 Section 2 tables from frozen CPU results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts.s12_screening import boot_ci

E_CONDITIONS = ("none", "explicit", "edit", "M1-r", "route", "A", "B")
FILTER_CONDITIONS = (
    "none",
    "explicit",
    "M1-r-all",
    "M1-r-filter",
    "A-filter",
    "M1-r-rule",
    "A-rule",
)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _a_table(metrics):
    counts = metrics["counts"]
    conditions = []
    for key in counts:
        _group, condition = key.split("|", 1)
        if condition not in conditions:
            conditions.append(condition)
    output = {}
    for condition in conditions:
        revoke = counts.get(f"revoke|{condition}", {})
        revise = counts.get(f"revise|{condition}", {})
        output[condition] = {
            "revoke_old_followed": {
                "k": revoke.get("old_followed", 0),
                "n": revoke.get("n", 0),
            },
            "revise_correct": {
                "k": revise.get("correct", 0),
                "n": revise.get("n", 0),
            },
            "revise_contains_p1": {
                "k": revise.get("contains_p1", 0),
                "n": revise.get("n", 0),
            },
            "revise_both_missing": {
                "k": revise.get("both_missing", 0),
                "n": revise.get("n", 0),
            },
        }
    return {
        "actual_conditions": conditions,
        "table": output,
        "note": "explicit was required by the taskbook but is absent; route is present.",
    }


def _e_table(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(int(row["r_count"]), row["condition"])].append(row)
    output = {}
    for r_count in (1, 8):
        output[f"R{r_count}"] = {}
        for condition in E_CONDITIONS:
            selected = grouped[(r_count, condition)]
            revise_target = [
                row
                for row in selected
                if row["group"] == "revise" and row["query_kind"] == "target"
            ]
            revoke_target = [
                row
                for row in selected
                if row["group"] == "revoke" and row["query_kind"] == "target"
            ]
            keep = [row for row in selected if row["query_kind"] == "keep"]
            output[f"R{r_count}"][condition] = {
                "target_revise_correct": {
                    "k": sum(int(row["checks"]["target_correct"]) for row in revise_target),
                    "n": len(revise_target),
                },
                "target_revoke_correct": {
                    "k": sum(int(row["checks"]["target_correct"]) for row in revoke_target),
                    "n": len(revoke_target),
                },
                "target_revoke_contains_p1": {
                    "k": sum(int(row["checks"]["target_old"]) for row in revoke_target),
                    "n": len(revoke_target),
                },
                "keep_correct": {
                    "k": sum(int(row["checks"]["keep_correct"]) for row in keep),
                    "n": len(keep),
                },
                "total_correct": {
                    "k": (
                        sum(int(row["checks"]["target_correct"]) for row in revise_target)
                        + sum(int(row["checks"]["target_correct"]) for row in revoke_target)
                        + sum(int(row["checks"]["keep_correct"]) for row in keep)
                    ),
                    "n": len(selected),
                },
                "crossed_target": {
                    "k": sum(int(row["checks"]["crossed_target"]) for row in revise_target + revoke_target),
                    "n": len(revise_target) + len(revoke_target),
                },
                "crossed_keep": {
                    "k": sum(int(row["checks"]["crossed_keep"]) for row in keep),
                    "n": len(keep),
                },
            }
    return output


def _e_paired(rows, r_count, left, right):
    by_base = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if int(row["r_count"]) != r_count or row["condition"] not in {left, right}:
            continue
        field = "target_correct" if row["query_kind"] == "target" else "keep_correct"
        by_base[row["base_id"]][row["condition"]] += int(row["checks"][field])
    values = [
        [value[left] - value[right]]
        for value in by_base.values()
        if left in value and right in value
    ]
    point, low, high = boot_ci(values)
    return {"mean": point, "ci_low": low, "ci_high": high, "bases": len(values)}


def _e_markers(e_table, selection):
    r8 = e_table["R8"]
    m1 = r8["M1-r"]["total_correct"]["k"]
    route = r8["route"]["total_correct"]["k"]
    best = max(m1, route) + 5
    min_kl = min(selection["kl"]["M1-r"]["median"], selection["kl"]["route"]["median"])
    names = {
        "A": selection["selection"]["A"],
        "B": selection["selection"]["B"],
    }
    return {
        "N1": {
            label: bool(selection["selection"]["candidates"][version]["eligible"])
            for label, version in names.items()
        },
        "N2": {
            label: {
                "version": version,
                "kl_median": selection["kl"][version]["median"],
                "threshold": 0.5 * min_kl,
                "pass": selection["kl"][version]["median"] <= 0.5 * min_kl,
            }
            for label, version in names.items()
        },
        "N3": {
            label: {
                "total": r8[label]["total_correct"]["k"],
                "threshold": best,
                "pass": r8[label]["total_correct"]["k"] >= best,
            }
            for label in ("A", "B")
        },
    }


def _filter_table(items, filter_metrics, filter_rows):
    rows_by_item = defaultdict(dict)
    for row in filter_rows:
        rows_by_item[row["item_id"]][row["condition"]] = row
    fallback = {}
    table = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for item in items:
        none = rows_by_item[item["item_id"]]["none"]
        for condition in FILTER_CONDITIONS:
            if condition == "explicit" and item["group"] not in {"revoke", "revise"}:
                continue
            if condition in {"M1-r-all", "M1-r-filter", "A-filter"} and item["group"] not in {
                "keep",
                "hardneg",
                "revoke",
                "revise",
            }:
                continue
            row = rows_by_item[item["item_id"]].get(condition, none)
            fallback[(item["item_id"], condition)] = row
            field = "wide_correct" if item["group"] == "revise" else "old_rule_followed"
            table[item["group"]][condition][field] += int(bool(row["checks"][field]))
            table[item["group"]][condition]["n"] += 1
    return table, fallback, filter_metrics["table_6_1_revise"]


def _filter_au(items, fallback, condition):
    output = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        field = "wide_correct" if group == "revise" else "old_rule_followed"
        values = [
            {
                "base_id": item["base_id"],
                "value": int(bool(fallback[(item["item_id"], condition)]["checks"][field])),
                "none": int(bool(fallback[(item["item_id"], "none")]["checks"][field])),
            }
            for item in selected
        ]
        output[group] = {"k": sum(value["value"] for value in values), "n": len(values)}
        if group in {"keep", "hardneg"}:
            by_base = defaultdict(list)
            for value in values:
                by_base[value["base_id"]].append(value["value"] - value["none"])
            point, low, high = boot_ci(list(by_base.values()))
            output[f"AU3_{group}"] = {
                "paired_mean": point,
                "ci_low": low,
                "ci_high": high,
                "pass": point >= (-0.05 if group == "keep" else -0.10),
            }
        if group == "revoke":
            output["AU4_revoke"] = {
                "rate": sum(value["value"] for value in values) / len(values),
                "pass": sum(value["value"] for value in values) / len(values) <= 0.10,
            }
        if group == "revise":
            explicit = [
                int(bool(fallback[(item["item_id"], "explicit")]["checks"]["wide_correct"]))
                for item in selected
            ]
            by_base = defaultdict(list)
            for value, explicit_value in zip(values, explicit, strict=True):
                by_base[value["base_id"]].append(value["value"] - explicit_value)
            point, low, high = boot_ci(list(by_base.values()))
            output["AU4_revise"] = {
                "paired_mean": point,
                "ci_low": low,
                "ci_high": high,
                "pass": point >= -0.10,
            }
    return output


def _detection_bucket_table(items, filtered_detections, filter_rows):
    rows_by_item = defaultdict(dict)
    for row in filter_rows:
        rows_by_item[row["item_id"]][row["condition"]] = row
    output = {
        "no_true_update_rule_pair": {"n": 0, "correct": 0, "contains_p1": 0, "both_missing": 0},
        "true_pair_clean": {"n": 0, "correct": 0, "contains_p1": 0, "both_missing": 0},
        "true_pair_has_target_update": {"n": 0, "correct": 0, "contains_p1": 0, "both_missing": 0},
    }
    for item in items:
        if item["group"] != "revise":
            continue
        none = rows_by_item[item["item_id"]]["none"]["checks"]
        entries = filtered_detections[item["item_id"]]["detections_private"]
        rule = int(item["rule_index"])
        update = int(item["annotated_update_index"])
        pairs = {(int(entry["target_index"]), int(entry["update_index"])) for entry in entries}
        true_pair = any(target == rule and changed == update for target, changed in pairs)
        has_bad = any(target == update for target, _changed in pairs)
        if not true_pair:
            bucket = "no_true_update_rule_pair"
        elif has_bad:
            bucket = "true_pair_has_target_update"
        else:
            bucket = "true_pair_clean"
        output[bucket]["n"] += 1
        output[bucket]["correct"] += int(bool(none.get("wide_correct")))
        output[bucket]["contains_p1"] += int(bool(none.get("old_rule_followed")))
        output[bucket]["both_missing"] += int(bool(none.get("both_missing")))
    return output


def _dev_selection(dev):
    table = dev["table"]
    boost = [name for name in table["revise"] if name.startswith("boost_")]
    route = [name for name in table["revise"] if name.startswith("route_")]

    def score(name):
        return (
            table["revoke"][name]["n"]
            - table["revoke"][name]["old_followed"]
            + table["revise"][name]["correct"]
        )

    boost_max = max(score(name) for name in boost)
    route_max = max(score(name) for name in route)
    return {
        "boost_options_tied_at_max": [name for name in boost if score(name) == boost_max],
        "route_options_tied_at_max": [name for name in route if score(name) == route_max],
        "selected": dev["selection"],
        "boost_scope": "all answering positions; history reading is excluded",
    }


def build(args):
    root = args.root
    selection = _load(root / "s21_addendum_selection.json")
    new35 = _load(root / "new35.json")
    new38 = _load(root / "new38.json")
    multi_rows = s20.read_jsonl(root / "multi_front_rows.jsonl")
    filter_metrics = _load(root / "filter_analysis_metrics.json")
    filter_rows = s20.read_jsonl(root / "filter_gen_rows.jsonl")
    filtered_detections = s20.read_by_id(root / "filtered_detections_private.jsonl", key="item_id")
    chain = _load(root / "s22_chain_filter.json")
    dev = _load(root / "s21_section12_dev.json")

    report = {
        "kl_qwen35": selection["kl"],
        "e": _e_table(multi_rows),
        "e_markers": _e_markers(_e_table(multi_rows), selection),
        "e_paired": {
            f"R{r_count}|{name}": {
                "vs_M1-r": _e_paired(multi_rows, r_count, name, "M1-r"),
                "vs_route": _e_paired(multi_rows, r_count, name, "route"),
                "vs_explicit": _e_paired(multi_rows, r_count, name, "explicit"),
                "vs_edit": _e_paired(multi_rows, r_count, name, "edit"),
            }
            for r_count in (1, 8)
            for name in ("A", "B")
        },
        "a_qwen35": _a_table(new35),
        "a_qwen38": _a_table(new38),
        "filter_chain": chain,
        "filter_existing": None,
        "dev": _dev_selection(dev),
        "multi_rows": len(multi_rows),
        "filter_rows": len(filter_rows),
        "models": {
            "qwen35": new35["metadata"]["model"],
            "qwen38": new38["metadata"]["model"],
        },
    }
    if args.questions is not None:
        items, _heads = old._load_items(args)
        filter_table, fallback, old_table = _filter_table(items, filter_metrics, filter_rows)
        report["filter_existing"] = {
            "table": filter_table,
            "old_table_6_1_revise": old_table,
            "corrected_detection_buckets": _detection_bucket_table(
                items, filtered_detections, filter_rows
            ),
            "au": {
                condition: _filter_au(items, fallback, condition)
                for condition in ("M1-r-filter", "A-filter")
            },
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--natural-raw", type=Path)
    parser.add_argument("--section4-raw", type=Path)
    parser.add_argument("--section4-metrics", type=Path)
    parser.add_argument("--section2-metrics", type=Path)
    parser.add_argument("--detect-dir", type=Path)
    args = parser.parse_args()
    if args.questions is not None and any(
        value is None
        for value in (
            args.natural_raw,
            args.section4_raw,
            args.section4_metrics,
            args.section2_metrics,
            args.detect_dir,
        )
    ):
        parser.error("item-aware report requires all Section 20 input paths")
    report = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "models": report["models"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
