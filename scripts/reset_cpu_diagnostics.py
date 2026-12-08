#!/usr/bin/env python3
"""CPU diagnostics for S5/S6b ReSet tables and requested subsets."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from seahaze.reset.metrics import bootstrap_mean_ci


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_named(value: str):
    name, separator, path = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def _summary(rows):
    if not rows:
        return {"n": 0, "gated_score": None, "raw_score": None, "invalid_rate": None, "median_words": None}
    words = sorted(int(row.get("word_count", 0)) for row in rows)
    by_base = defaultdict(list)
    for row in rows:
        by_base[str(row.get("base_id", row["item_id"]))].append(
            float(row.get("gated_correct", False))
        )
    interval = bootstrap_mean_ci(by_base.values(), draws=1000)
    return {
        "n": len(rows),
        "gated_score": statistics.fmean(float(row.get("gated_correct", False)) for row in rows),
        "raw_score": statistics.fmean(float(row.get("raw_correct", False)) for row in rows),
        "invalid_rate": statistics.fmean(not bool(row.get("valid", False)) for row in rows),
        "median_words": statistics.median(words),
        "gated_ci_low": interval["ci_low"],
        "gated_ci_high": interval["ci_high"],
    }


def _cells(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["reset_type"], row["operation"], row["ambiguity"])].append(row)
    return {
        f"{key[0]}|{key[1]}|{key[2]}": _summary(value)
        for key, value in sorted(grouped.items())
    }


def _condition_table(rows, conditions):
    return {
        condition: {
            "overall": _summary(selected := [row for row in rows if row["condition"] == condition]),
            "cells": _cells(selected),
        }
        for condition in conditions
    }


def _attach_items(rows, items):
    by_id = {item["item_id"]: item for item in items}
    output = []
    for row in rows:
        item = by_id.get(row["item_id"])
        if item is None:
            continue
        output.append(
            {
                **row,
                "twin_item_id": item.get("twin_item_id"),
                "twin_of": item.get("twin_of"),
            }
        )
    return output


def _twin_differences(rows):
    keyed = {(row["item_id"], row["condition"]): row for row in rows}
    grouped = defaultdict(list)
    for row in rows:
        twin_id = row.get("twin_item_id")
        if not twin_id:
            continue
        twin = keyed.get((twin_id, row["condition"]))
        if twin is None:
            continue
        key = (row["condition"], row["reset_type"], row["operation"], row["ambiguity"])
        grouped[key].append(float(twin.get("gated_correct", False)) - float(row.get("gated_correct", False)))
    output = {}
    for key, values in sorted(grouped.items()):
        output["|".join(key)] = {
            "n": len(values),
            "mean": statistics.fmean(values),
        }
    return output


def _twin_overall(rows):
    keyed = {(row["item_id"], row["condition"]): row for row in rows}
    grouped = defaultdict(list)
    for row in rows:
        twin_id = row.get("twin_item_id")
        if not twin_id:
            continue
        twin = keyed.get((twin_id, row["condition"]))
        if twin is None:
            continue
        grouped[row["condition"]].append(
            float(twin.get("gated_correct", False))
            - float(row.get("gated_correct", False))
        )
    return {
        condition: {
            "n": len(values),
            "mean": statistics.fmean(values),
        }
        for condition, values in sorted(grouped.items())
    }


def _measurable_types(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["operation"] == "keep":
            grouped[row["reset_type"]].append(row)
    output = {}
    for reset_type, values in sorted(grouped.items()):
        item = _summary(values)
        item["measurable"] = bool(item["gated_score"] is not None and item["gated_score"] >= 0.8)
        output[reset_type] = item
    return output


def _measurable_cells(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["operation"] == "keep":
            grouped[(row["reset_type"], str(row["r_count"]), str(row["history_tokens"]))].append(row)
    output = {}
    for key, values in sorted(grouped.items()):
        if len(values) < 8:
            continue
        value = _summary(values)
        value["measurable"] = bool(value["gated_score"] is not None and value["gated_score"] >= 0.8)
        output["|".join(key)] = value
    return output


def _filter_types(rows, types):
    return [row for row in rows if row["reset_type"] in types]


def _filter_ids(rows, ids):
    return [row for row in rows if row["item_id"] in ids]


def _detection_rates(items, detections):
    by_id = {row["item_id"]: row.get("detections_private", []) for row in detections}
    grouped = defaultdict(list)
    for item in items:
        grouped[item["reset_type"]].append(item)
    output = {}
    for reset_type, selected in sorted(grouped.items()):
        detected = 0
        changed = [item for item in selected if item["operation"] in {"revoke", "revise"}]
        exact = 0
        target_hit = 0
        for item in selected:
            entries = by_id.get(item["item_id"], [])
            detected += bool(entries)
            if item["operation"] not in {"revoke", "revise"}:
                continue
            expected_target = int(item["positions"]["setting_message_index"])
            expected_update = int(item["positions"]["update_message_index"])
            pairs = {(int(row["target_index"]), int(row["update_index"])) for row in entries}
            exact += (expected_target, expected_update) in pairs
            target_hit += any(pair[0] == expected_target for pair in pairs)
        output[reset_type] = {
            "n": len(selected),
            "items_with_detection": detected,
            "item_detection_rate": detected / len(selected),
            "changed_n": len(changed),
            "changed_exact_pair": exact,
            "changed_exact_pair_rate": exact / len(changed) if changed else None,
            "changed_target_hit": target_hit,
            "changed_target_hit_rate": target_hit / len(changed) if changed else None,
            "cells": {},
        }
        cell_groups = defaultdict(list)
        for item in selected:
            cell_groups[(item["operation"], item["ambiguity"])].append(item)
        for (operation, ambiguity), values in sorted(cell_groups.items()):
            any_count = sum(bool(by_id.get(item["item_id"], [])) for item in values)
            changed_values = [
                item for item in values if item["operation"] in {"revoke", "revise"}
            ]
            exact_count = 0
            target_count = 0
            for item in changed_values:
                expected_target = int(item["positions"]["setting_message_index"])
                expected_update = int(item["positions"]["update_message_index"])
                pairs = {
                    (int(row["target_index"]), int(row["update_index"]))
                    for row in by_id.get(item["item_id"], [])
                }
                exact_count += (expected_target, expected_update) in pairs
                target_count += any(pair[0] == expected_target for pair in pairs)
            output[reset_type]["cells"][f"{operation}|{ambiguity}"] = {
                "n": len(values),
                "items_with_detection": any_count,
                "item_detection_rate": any_count / len(values),
                "changed_n": len(changed_values),
                "changed_exact_pair": exact_count,
                "changed_exact_pair_rate": exact_count / len(changed_values) if changed_values else None,
                "changed_target_hit": target_count,
                "changed_target_hit_rate": target_count / len(changed_values) if changed_values else None,
            }
    return output


def _funnel(paths):
    values = {}
    for name, path in paths:
        values[name] = json.loads(path.read_text(encoding="utf-8"))
    return values


def run(args) -> int:
    s5_items = _read_jsonl(args.s5_items)
    s6b_items = _read_jsonl(args.s6b_items)
    s5_models = {}
    s5_model_rows = {}
    all_s5 = []
    qwen_none_rows = []
    for name, path in args.s5_model:
        rows = _attach_items(_read_jsonl(path), s5_items)
        if name == "qwen":
            qwen_none_rows = [row for row in rows if row["condition"] == "none"]
        s5_models[name] = {
            "conditions": _condition_table(rows, ("none", "latest")),
            "twin_differences": _twin_differences(rows),
            "twin_overall": _twin_overall(rows),
        }
        s5_model_rows[name] = rows
        all_s5.extend(rows)
    measurable = _measurable_types(qwen_none_rows)
    measurable_types = {key for key, value in measurable.items() if value["measurable"]}
    measurable_cells = _measurable_cells(qwen_none_rows)

    s6b_rows = []
    for path in args.s6b_scored:
        s6b_rows.extend(_attach_items(_read_jsonl(path), s6b_items))
    s6b_unique = {}
    for row in s6b_rows:
        s6b_unique.setdefault((row["item_id"], row["condition"]), row)
    s6b_rows = list(s6b_unique.values())
    s6b_conditions = (
        "none",
        "latest",
        "explicit",
        "ledger",
        "v4-auto",
        "v4-given",
        "VS-inf",
        "InstABoost-auto",
        "rewrite-auto",
        "CICM-original-auto",
        "CICM-extended-auto",
    )
    explicit_ids = {
        row["item_id"]
        for row in s6b_rows
        if row["condition"] == "explicit" and row.get("gated_correct", False)
    }
    s5_explicit_ids = explicit_ids & {item["item_id"] for item in s5_items}
    report = {
        "s5": {
            "models": s5_models,
            "measurable_types": measurable,
            "measurable_cells": measurable_cells,
            "measurable_type_subset": {
                name: {
                    "conditions": _condition_table(
                        _filter_types(rows, measurable_types),
                        ("none", "latest"),
                    ),
                    "twin_differences": _twin_differences(
                        _filter_types(rows, measurable_types)
                    ),
                    "twin_overall": _twin_overall(
                        _filter_types(rows, measurable_types)
                    ),
                }
                for name, rows in (
                    (name, _filter_types(_attach_items(_read_jsonl(path), s5_items), measurable_types))
                    for name, path in args.s5_model
                )
            },
            "explicit_correct_overlap": {
                "items": len(s5_explicit_ids),
                "models": {
                    name: {
                        "items": len(
                            {
                                row["item_id"]
                                for row in rows
                                if row["item_id"] in s5_explicit_ids
                            }
                        ),
                        "conditions": _condition_table(
                            _filter_ids(rows, s5_explicit_ids),
                            ("none", "latest"),
                        ),
                    }
                    for name, rows in s5_model_rows.items()
                },
            },
        },
        "s6b": {
            "conditions": _condition_table(s6b_rows, s6b_conditions),
            "measurable_type_subset": _condition_table(
                _filter_types(s6b_rows, measurable_types),
                s6b_conditions,
            ),
            "explicit_correct_subset": {
                "items": len(explicit_ids),
                "conditions": _condition_table(
                    _filter_ids(s6b_rows, explicit_ids),
                    s6b_conditions,
                ),
            },
            "v4_detection_by_type": _detection_rates(
                s6b_items,
                _read_jsonl(args.s6b_detections),
            ),
        },
        "funnel": _funnel(args.funnel),
        "lva": {
            "status": "NOT_COMPUTED_MISSING_DESIGN_FRAMEWORK_S6",
            "reason": "design framework v1 section 6 was not found in the repository or searchable attachments",
        },
    }
    battle = []
    s6b_cells = defaultdict(list)
    for row in s6b_rows:
        if row["condition"] in {"none", "v4-given"}:
            key = (row["reset_type"], row["operation"], row["ambiguity"])
            s6b_cells[(key, row["condition"])].append(row)
    for key in sorted({key for key, _condition in s6b_cells}):
        none_rows = s6b_cells.get((key, "none"), [])
        given_rows = s6b_cells.get((key, "v4-given"), [])
        if not none_rows or not given_rows:
            continue
        n = len(none_rows)
        none_score = statistics.fmean(
            float(row.get("gated_correct", False)) for row in none_rows
        )
        given_score = statistics.fmean(
            float(row.get("gated_correct", False)) for row in given_rows
        )
        if n >= 10 and none_score < 0.5 and given_score - none_score >= 0.15:
            battle.append(
                {
                    "cell": "|".join(key),
                    "n": n,
                    "none_gated": none_score,
                    "v4_given_gated": given_score,
                    "gain": given_score - none_score,
                }
            )
    report["s6b"]["battle_cells"] = battle
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "cpu_diagnostics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(args.out / "cpu_diagnostics.json")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s5-items", type=Path, required=True)
    parser.add_argument("--s6b-items", type=Path, required=True)
    parser.add_argument("--s5-model", action="append", type=_parse_named, required=True)
    parser.add_argument("--s6b-scored", action="append", type=Path, required=True)
    parser.add_argument("--s6b-detections", type=Path, required=True)
    parser.add_argument("--funnel", action="append", type=_parse_named, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
