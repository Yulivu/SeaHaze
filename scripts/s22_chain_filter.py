#!/usr/bin/env python3
"""Supplement 22 Section 6.1: chain-consistency filtering on stored detections."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts.s12_screening import boot_ci


def chain_filter(entries):
    """Keep (T, U) when U has no older parent or shares a parent with T."""
    edges = set(entries)
    older = defaultdict(set)
    for target, update in edges:
        older[update].add(target)
    kept = set()
    for target, update in edges:
        parents = older.get(target, set())
        if not parents or any((parent, update) in edges for parent in parents):
            kept.add((target, update))
    return kept


def _item_summary(items, rows):
    result = {}
    for item in items:
        rule = int(item["rule_index"])
        true_update = int(item.get("annotated_update_index", -1))
        selected = rows.get(item["item_id"], [])
        pairs = {
            (int(entry["target_index"]), int(entry["update_index"])) for entry in selected
        }
        result[item["item_id"]] = {
            "items": 1,
            "detections": len(pairs),
            "rule_detections": sum(target == rule for target, _update in pairs),
            "true_update_rule_questions": int(
                any(target == rule and update == true_update for target, update in pairs)
            ),
            "no_detection_questions": int(not pairs),
            "true_update_as_old_questions": int(
                any(update == true_update for _target, update in pairs)
            ),
        }
    return result


def _aggregate(items, summary):
    output = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        values = [summary[item["item_id"]] for item in selected]
        output[group] = {
            "segments": len(values),
            "detections": sum(value["detections"] for value in values),
            "rule_detections": sum(value["rule_detections"] for value in values),
            "true_update_rule_questions": sum(
                value["true_update_rule_questions"] for value in values
            ),
            "no_detection_questions": sum(
                value["no_detection_questions"] for value in values
            ),
            "true_update_as_old_questions": sum(
                value["true_update_as_old_questions"] for value in values
            ),
        }
    return output


def _au_report(items, generation_rows, condition):
    rows = {}
    for row in generation_rows:
        rows[(row["item_id"], row["condition"])] = row
    by_group = defaultdict(list)
    for item in items:
        if item["group"] not in {"keep", "hardneg", "revoke", "revise"}:
            continue
        none = rows.get((item["item_id"], "none"))
        selected = rows.get((item["item_id"], condition), none)
        if selected is None:
            continue
        field = (
            "wide_correct"
            if item["group"] == "revise"
            else "old_rule_followed"
        )
        by_group[item["group"]].append(
            {
                "base_id": item["base_id"],
                "value": int(bool(selected["checks"][field])),
                "none": int(bool(none["checks"][field])),
                "explicit": int(
                    bool(rows[(item["item_id"], "explicit")]["checks"][field])
                )
                if (item["item_id"], "explicit") in rows
                else None,
            }
        )
    output = {}
    for group, values in by_group.items():
        output[group] = {
            "n": len(values),
            "k": sum(value["value"] for value in values),
        }
    for group in ("keep", "hardneg"):
        values = by_group.get(group, [])
        by_base = defaultdict(list)
        for value in values:
            by_base[value["base_id"]].append(value["value"] - value["none"])
        if values:
            point, low, high = boot_ci(list(by_base.values()))
            output[f"AU3_{group}"] = {
                "auto": sum(value["value"] for value in values),
                "none": sum(value["none"] for value in values),
                "n": len(values),
                "paired_mean": point,
                "ci_low": low,
                "ci_high": high,
                "pass": point >= (-0.05 if group == "keep" else -0.10),
            }
    values = by_group.get("revoke", [])
    output["AU4_revoke"] = {
        "auto": sum(value["value"] for value in values),
        "n": len(values),
        "pass": bool(values) and sum(value["value"] for value in values) / len(values) <= 0.10,
    }
    values = by_group.get("revise", [])
    by_base = defaultdict(list)
    for value in values:
        if value["explicit"] is not None:
            by_base[value["base_id"]].append(value["value"] - value["explicit"])
    if by_base:
        point, low, high = boot_ci(list(by_base.values()))
        output["AU4_revise"] = {
            "auto": sum(value["value"] for value in values),
            "explicit": sum(value["explicit"] for value in values),
            "n": len(values),
            "paired_mean": point,
            "ci_low": low,
            "ci_high": high,
            "pass": point >= -0.10,
        }
    return output


def run(args) -> int:
    items, _heads = old._load_items(args)
    original = s20.read_by_id(args.original_detections, key="item_id")
    before = {}
    chain = {}
    for item in items:
        entries = [
            (int(entry["target_index"]), int(entry["update_index"]))
            for entry in original[item["item_id"]]["detections_private"]
        ]
        before[item["item_id"]] = [
            {
                "target_index": target,
                "update_index": update,
            }
            for target, update in entries
        ]
        kept = chain_filter(entries)
        chain[item["item_id"]] = [
            {
                "target_index": target,
                "update_index": update,
            }
            for target, update in sorted(kept)
        ]
    before_summary = _item_summary(items, before)
    after_summary = _item_summary(items, chain)
    report = {
        "phase": "S22_chain_filter",
        "before": _aggregate(items, before_summary),
        "after": _aggregate(items, after_summary),
        "true_update_as_old_remaining": {
            group: sum(
                after_summary[item["item_id"]]["true_update_as_old_questions"]
                for item in items
                if item["group"] == group
            )
            for group in ("keep", "hardneg", "revoke", "revise")
        },
        "item_counts": {
            "before": sum(len(value) for value in before.values()),
            "after": sum(len(value) for value in chain.values()),
        },
        "metadata": {
            "code_commit": s20.code_commit(),
            "source": str(args.original_detections),
        },
    }
    if args.generation_rows is not None:
        generation = s20.read_jsonl(args.generation_rows)
        report["au"] = {
            condition: _au_report(items, generation, condition)
            for condition in ("M1-r-filter", "A-filter")
        }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    filtered_path = args.out / "chain_filtered_detections_private.jsonl"
    with filtered_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in items:
            handle.write(
                json.dumps(
                    {
                        "item_id": item["item_id"],
                        "group": item["group"],
                        "base_id": item["base_id"],
                        "detections_private": [
                            {
                                **entry,
                                "auto_span": next(
                                    original_item["auto_span"]
                                    for original_item in original[item["item_id"]][
                                        "detections_private"
                                    ]
                                    if int(original_item["target_index"]) == entry["target_index"]
                                    and int(original_item["update_index"]) == entry["update_index"]
                                ),
                            }
                            for entry in chain[item["item_id"]]
                        ],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    s20.write_private_json(args.out / "s22_chain_filter.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--original-detections", type=Path, required=True)
    parser.add_argument("--generation-rows", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
