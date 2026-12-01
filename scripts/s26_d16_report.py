#!/usr/bin/env python3
"""Supplement 26 Section 3 report and Y selection."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts.s12_screening import boot_ci
from scripts.s26_d16_core import THETA, VARIANTS, pick_winner

CANDIDATES = ("D16n", "D16n-low", "D16", "D16-low", "b1")


def _rows(path: Path):
    return list(s20.read_jsonl(path))


def _key(row):
    if row.get("item_id") is not None:
        return row["item_id"], "item"
    if "query_kind" in row and row["query_kind"] is not None:
        return row["base_id"], row["query_kind"]
    return row["base_id"], "target"


def _a_outcome(row):
    checks = row["checks"]
    return int(bool(checks["correct"] if row["group"] == "revise" else not checks["old_followed"]))


def _f_outcome(row):
    checks = row["checks"]
    return int(bool(checks["keep_correct"] if row["query_kind"] == "keep" else checks["target_correct"]))


def _combine_a(existing, new, d_rows, theta2):
    by_item = defaultdict(dict)
    for row in existing:
        by_item[row["item_id"]][row["condition"]] = row
    new_by_item = defaultdict(dict)
    for row in new:
        new_by_item[row["item_id"]][row["condition"]] = row
    d_by_item = {row["item_id"]: row for row in d_rows}
    combined = defaultdict(list)
    for item_id, values in by_item.items():
        drow = d_by_item[item_id]
        for condition in ("none", "b1", "L16", "explicit", "edit", "route"):
            if condition in values:
                row = dict(values[condition])
                row["group"] = drow["group"]
                row["base_id"] = drow["base_id"]
                combined[condition].append(row)
        combined["b1-run"].append(new_by_item[item_id]["b1"])
        combined["remind-all"].append(new_by_item[item_id]["remind-all"])
        for variant in VARIANTS:
            threshold = THETA if variant in {"D16", "D16n"} else theta2
            fire = float(drow["d_values"][pick_winner(drow["d_values"])]) > threshold
            if fire:
                source = "L16"
            else:
                source = "none" if "n" in variant.replace("-low", "") else "b1"
            row = dict(values[source])
            row["group"] = drow["group"]
            row["base_id"] = drow["base_id"]
            row["condition"] = variant
            row["copied_source"] = source
            combined[variant].append(row)
    return combined


def _combine_f1(existing, new, d_rows, theta2):
    by_item = defaultdict(dict)
    for row in existing:
        if int(row["r_count"]) == 1:
            by_item[(row["base_id"], row["query_kind"])][row["condition"]] = row
    new_by_item = defaultdict(dict)
    for row in new:
        new_by_item[(row["base_id"], row["query_kind"])][row["condition"]] = row
    d_by_item = {(row["base_id"], row["query_label"]): row for row in d_rows}
    combined = defaultdict(list)
    for key, values in by_item.items():
        drow = d_by_item[key]
        for condition in ("none", "b1", "L16", "explicit", "edit", "route"):
            if condition in values:
                combined[condition].append(values[condition])
        combined["b1-run"].append(new_by_item[key]["b1"])
        combined["remind-all"].append(new_by_item[key]["remind-all"])
        for variant in VARIANTS:
            threshold = THETA if variant in {"D16", "D16n"} else theta2
            fire = float(drow["d_values"][pick_winner(drow["d_values"])]) > threshold
            source = "L16" if fire else (
                "none" if "n" in variant.replace("-low", "") else "b1"
            )
            row = dict(values[source])
            row["condition"] = variant
            row["copied_source"] = source
            combined[variant].append(row)
    return combined


def _table(rows, category):
    table = {}
    for condition, values in rows.items():
        entry = {"n": len(values)}
        if category == "a":
            entry["revoke_old_followed"] = sum(
                row["group"] == "revoke" and row["checks"]["old_followed"]
                for row in values
            )
            entry["revise_correct"] = sum(
                row["group"] == "revise" and row["checks"]["correct"]
                for row in values
            )
            entry["revise_contains_p1"] = sum(
                row["group"] == "revise" and row["checks"]["has_p1"]
                for row in values
            )
            entry["revise_both_missing"] = sum(
                row["group"] == "revise" and row["checks"]["both_missing"]
                for row in values
            )
            entry["total_correct"] = (
                76
                - int(entry["revoke_old_followed"])
                + int(entry["revise_correct"])
            )
            entry["total_n"] = len(values)
        else:
            entry["revise_correct"] = sum(
                row["group"] == "revise"
                and row["query_kind"].startswith("target")
                and row["checks"]["target_correct"]
                for row in values
            )
            entry["revoke_correct"] = sum(
                row["group"] == "revoke"
                and row["query_kind"].startswith("target")
                and row["checks"]["target_correct"]
                for row in values
            )
            entry["keep_correct"] = sum(
                row["query_kind"] == "keep" and row["checks"]["keep_correct"]
                for row in values
            )
            entry["target_total"] = entry["revise_correct"] + entry["revoke_correct"]
            entry["total_correct"] = entry["target_total"] + entry["keep_correct"]
            entry["crossed_target"] = sum(
                row["query_kind"].startswith("target") and row["checks"]["crossed_target"]
                for row in values
            )
            entry["crossed_keep"] = sum(
                row["query_kind"] == "keep" and row["checks"]["crossed_keep"]
                for row in values
            )
        table[condition] = entry
    return table


def _value(row, category):
    return _a_outcome(row) if category == "a" else _f_outcome(row)


def _paired(rows, left, right, category):
    by_key = defaultdict(dict)
    for row in rows[left]:
        by_key[_key(row)][left] = _value(row, category)
    for row in rows[right]:
        by_key[_key(row)][right] = _value(row, category)
    values = []
    for key, pair in by_key.items():
        if left in pair and right in pair:
            values.append((key[0], pair[left] - pair[right]))
    grouped = defaultdict(list)
    for base, value in values:
        grouped[base].append(value)
    point, low, high = boot_ci(list(grouped.values()))
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "bases": len(grouped),
        "items": len(values),
    }


def _count_difference(rows, left, right, category):
    left_values = {_key(row): _value(row, category) for row in rows[left]}
    right_values = {_key(row): _value(row, category) for row in rows[right]}
    keys = sorted(set(left_values) & set(right_values))
    return {
        "not_paired": True,
        "difference": sum(left_values[key] - right_values[key] for key in keys),
        "items": len(keys),
    }


def _reproduction(existing, new, category):
    old = {}
    for row in existing:
        key = _key(row)
        if row["condition"] == "b1":
            old[key] = _value(row, category)
    fresh = {
        _key(row): _value(row, category)
        for row in new
        if row["condition"] == "b1"
    }
    keys = sorted(set(old) & set(fresh))
    return {
        "same": sum(old[key] == fresh[key] for key in keys),
        "n": len(keys),
        "rate": sum(old[key] == fresh[key] for key in keys) / len(keys),
    }


def _d_key_a(row):
    return row["item_id"], "item"


def _d_key_f(row):
    return row["base_id"], row["query_label"]


def _trigger_table(rows, d_by_key):
    output = {}
    for variant in VARIANTS:
        threshold = THETA if variant in {"D16", "D16n"} else None
        counts = defaultdict(int)
        for row in rows[variant]:
            key = _key(row)
            drow = d_by_key[key]
            selected_threshold = (
                THETA
                if variant in {"D16", "D16n"}
                else float(drow.get("theta2", 0.0))
            )
            if threshold is not None:
                selected_threshold = threshold
            fired = float(drow["max_d"]) > selected_threshold
            is_target = row.get("query_kind", "target").startswith("target")
            if fired:
                counts[row["group"]] += 1
                counts[f"{row['group']}|{row.get('query_kind', 'target')}"] += 1
                if is_target:
                    winner = drow.get("winner")
                    if winner == 0:
                        counts["target_winner_correct"] += 1
                    else:
                        counts["target_winner_wrong"] += 1
            elif is_target:
                counts["target_not_fired"] += 1
        output[variant] = dict(counts)
    return output


def _low_trigger_transitions(rows, d_by_key, original, low, category):
    output = defaultdict(lambda: {"wrong_to_correct": 0, "correct_to_wrong": 0, "new_fires": 0})
    for row in rows[low]:
        key = _key(row)
        drow = d_by_key[key]
        original_threshold = THETA
        low_threshold = float(drow["theta2"])
        if float(drow["max_d"]) <= original_threshold or float(drow["max_d"]) <= low_threshold:
            continue
        original_row = next(value for value in rows[original] if _key(value) == key)
        old = _value(original_row, category)
        new = _value(row, category)
        query = "keep" if row.get("query_kind") == "keep" else "target"
        bucket = f"{row['group']}|{query}"
        output[bucket]["new_fires"] += 1
        if old == 0 and new == 1:
            output[bucket]["wrong_to_correct"] += 1
        elif old == 1 and new == 0:
            output[bucket]["correct_to_wrong"] += 1
    return dict(output)


def _candidate_scores(tables):
    scores = {}
    for condition in CANDIDATES:
        values = []
        for name in ("a", "f1", "f8", "e8"):
            values.append(tables[name][condition]["total_correct"] / tables[name][condition]["n"])
        scores[condition] = {
            "a": values[0],
            "f1": values[1],
            "f8": values[2],
            "e8": values[3],
            "mean": sum(values) / len(values),
        }
    best = max(value["mean"] for value in scores.values())
    tied = {
        name
        for name, value in scores.items()
        if best - value["mean"] < 0.005
    }
    selected = next(name for name in CANDIDATES if name in tied)
    return {"scores": scores, "Y": selected}


def build(args):
    d_a_raw = _rows(args.d_a)
    a_meta = {row["item_id"]: row for row in d_a_raw}
    a_existing = []
    for raw in _rows(args.a_existing):
        row = dict(raw)
        meta = a_meta[row["item_id"]]
        row.setdefault("group", meta["group"])
        row.setdefault("base_id", meta["base_id"])
        a_existing.append(row)
    d_e8_raw = _rows(args.d_e8)
    e_groups = {row["base_id"]: row["group"] for row in d_e8_raw}
    a_rows = _combine_a(
        a_existing,
        _rows(args.a_new),
        _rows(args.d_a),
        args.theta2,
    )
    f1_rows = _combine_f1(
        _rows(args.f1_existing),
        _rows(args.f1_new),
        _rows(args.d_f1),
        args.theta2,
    )
    f8_rows = defaultdict(list)
    for row in _rows(args.f8_new):
        f8_rows[row["condition"]].append(row)
    for row in _rows(args.f8_existing):
        if row["condition"] in {"edit", "route"} and not f8_rows[row["condition"]]:
            f8_rows[row["condition"]].append(row)
    e8_rows = defaultdict(list)
    for row in _rows(args.e8_new):
        e8_rows[row["condition"]].append(row)
    for raw in _rows(args.e8_existing):
        row = dict(raw)
        parts = str(row.get("segment", "")).split("|")
        if len(parts) == 4:
            row.setdefault("group", e_groups[parts[2]])
            row.setdefault("query_kind", parts[3])
        if row["condition"] in {"edit", "route"} and not e8_rows[row["condition"]]:
            e8_rows[row["condition"]].append(row)
    tables = {
        "a": _table(a_rows, "a"),
        "f1": _table(f1_rows, "f"),
        "f8": _table(f8_rows, "f"),
        "e8": _table(e8_rows, "f"),
    }
    d_a = {_d_key_a(row): {**row, "theta2": args.theta2} for row in d_a_raw}
    d_f1 = {_d_key_f(row): {**row, "theta2": args.theta2} for row in _rows(args.d_f1)}
    d_f8 = {
        _d_key_f(row): {**row, "theta2": args.theta2}
        for path in (args.d_f8_target, args.d_f8_keep)
        for row in _rows(path)
    }
    d_e8 = {
        _d_key_f(row): {**row, "theta2": args.theta2}
        for row in d_e8_raw
    }
    report = {
        "phase": "S26_D16_report",
        "theta2": args.theta2,
        "tables": tables,
        "reproduction": {
            "a": _reproduction(a_existing, _rows(args.a_new), "a"),
            "f1": _reproduction(_rows(args.f1_existing), _rows(args.f1_new), "f"),
        },
        "paired": {},
        "triggers": {
            "a": _trigger_table(a_rows, d_a),
            "f1": _trigger_table(f1_rows, d_f1),
            "f8": _trigger_table(f8_rows, d_f8),
            "e8": _trigger_table(e8_rows, d_e8),
        },
        "low_trigger_transitions": {
            "a": {
                "D16": _low_trigger_transitions(a_rows, d_a, "D16", "D16-low", "a"),
                "D16n": _low_trigger_transitions(a_rows, d_a, "D16n", "D16n-low", "a"),
            },
            "f1": {
                "D16": _low_trigger_transitions(f1_rows, d_f1, "D16", "D16-low", "f"),
                "D16n": _low_trigger_transitions(f1_rows, d_f1, "D16n", "D16n-low", "f"),
            },
            "f8": {
                "D16": _low_trigger_transitions(f8_rows, d_f8, "D16", "D16-low", "f"),
                "D16n": _low_trigger_transitions(f8_rows, d_f8, "D16n", "D16n-low", "f"),
            },
            "e8": {
                "D16": _low_trigger_transitions(e8_rows, d_e8, "D16", "D16-low", "f"),
                "D16n": _low_trigger_transitions(e8_rows, d_e8, "D16n", "D16n-low", "f"),
            },
        },
        "Y_selection": _candidate_scores(tables),
    }
    reproduction = report["reproduction"]
    for name, rows in (("a", a_rows), ("f1", f1_rows), ("f8", f8_rows), ("e8", e8_rows)):
        category = "a" if name == "a" else "f"
        can_pair_reminder = name in {"f8", "e8"} or reproduction[name]["rate"] >= 0.98
        report["paired"][name] = {
            variant: {
                "minus_b1": _paired(rows, variant, "b1", category),
                "minus_remind": (
                    _paired(rows, variant, "remind-all", category)
                    if can_pair_reminder
                    else _count_difference(rows, variant, "remind-all", category)
                ),
            }
            for variant in VARIANTS
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-existing", type=Path, required=True)
    parser.add_argument("--a-new", type=Path, required=True)
    parser.add_argument("--d-a", type=Path, required=True)
    parser.add_argument("--f1-existing", type=Path, required=True)
    parser.add_argument("--f1-new", type=Path, required=True)
    parser.add_argument("--d-f1", type=Path, required=True)
    parser.add_argument("--f8-new", type=Path, required=True)
    parser.add_argument("--f8-existing", type=Path, required=True)
    parser.add_argument("--e8-new", type=Path, required=True)
    parser.add_argument("--e8-existing", type=Path, required=True)
    parser.add_argument("--d-f8-target", type=Path, required=True)
    parser.add_argument("--d-f8-keep", type=Path, required=True)
    parser.add_argument("--d-e8", type=Path, required=True)
    parser.add_argument("--theta2", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"Y": report["Y_selection"]["Y"], "scores": report["Y_selection"]["scores"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
