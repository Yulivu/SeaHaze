#!/usr/bin/env python3
"""Supplement 21 Sections 3.1-3.3 from frozen 11-28 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback
from scripts import s20_lookback_run as s20r


def _items(args):
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, _ = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in items:
        if item["group"] in {"revoke", "revise"}:
            item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
            item["annotated_update_index"] = int(item["update_index"])
    return items


def _exact_pair_id(item: dict[str, Any]) -> str:
    return f"{item['item_id']}|target={int(item['rule_index'])}|update={int(item['annotated_update_index'])}"


def _batch_layout(jobs, wanted: set[str]):
    locations = {}
    for start in range(0, len(jobs), 16):
        batch = jobs[start : start + 16]
        batch_id = start // 16
        digest = hashlib.sha256(
            "\n".join(sorted(str(job["pair_id"]) for job in batch)).encode()
        ).hexdigest()
        for job in batch:
            key = str(job["pair_id"])
            if key in wanted:
                locations[key] = {
                    "batch_id": batch_id,
                    "batch_size": len(batch),
                    "batch_digest": digest,
                    "pair_ids": [str(value["pair_id"]) for value in batch],
                    "target_text_private": str(job["target_text_private"]),
                    "update_text_private": str(job["update_text_private"]),
                }
    return locations


def _section31(args, items, attention):
    natural = [item for item in items if item["group"] in {"revoke", "revise"}]
    wanted = {_exact_pair_id(item) for item in natural}
    part2_rows = {
        row["pair_id"]: row
        for row in s20.read_jsonl(args.probe_dir / "judge_probe_private.jsonl")
        if row["judge"] == "J1"
    }
    part2_jobs = lookback.pair_jobs(items)
    part2_layout = _batch_layout(part2_jobs, wanted)
    candidates = s20r._candidate_map(items, attention, "sum", 2)
    part3_jobs = s20r._detection_pair_schedule(items, candidates)
    part3_layout = _batch_layout(part3_jobs, wanted)
    detections = s20.read_by_id(args.detect_dir / "detections_private.jsonl", key="item_id")
    table = {}
    differing = []
    for group in ("revoke", "revise"):
        counts = Counter()
        for item in natural:
            if item["group"] != group:
                continue
            pair_id = _exact_pair_id(item)
            p2 = bool(part2_rows[pair_id]["changed"])
            found = detections[item["item_id"]]["detections_private"]
            p3 = any(
                int(entry["target_index"]) == int(item["rule_index"])
                and int(entry["update_index"]) == int(item["annotated_update_index"])
                for entry in found
            )
            rank = lookback.rank_of(
                lookback.scored_spans(attention[item["item_id"]], "sum"),
                int(item["rule_index"]),
            )
            if p2 and p3:
                counts["both_yes"] += 1
            elif p2:
                counts["part2_only"] += 1
            elif p3:
                counts["part3_only"] += 1
            else:
                counts["both_no"] += 1
            if rank is None or rank > 2:
                counts["rule_not_top2"] += 1
            if p2 != p3:
                l2 = part2_layout[pair_id]
                l3 = part3_layout.get(pair_id)
                prompt2 = lookback.judge_prompt(
                    "J1",
                    l2["target_text_private"],
                    l2["update_text_private"],
                )
                prompt3 = lookback.judge_prompt(
                    "J1",
                    str(item["messages"][int(item["rule_index"])]["content"]),
                    str(item["messages"][int(item["annotated_update_index"])]["content"]),
                )
                differing.append(
                    {
                        "item_id": item["item_id"],
                        "group": group,
                        "prompt_sha_equal": hashlib.sha256(prompt2.encode()).hexdigest()
                        == hashlib.sha256(prompt3.encode()).hexdigest(),
                        "batch_digest_equal": bool(
                            l3 and l2["batch_digest"] == l3["batch_digest"]
                        ),
                        "batch_id_equal": bool(l3 and l2["batch_id"] == l3["batch_id"]),
                        "batch_size_equal": bool(l3 and l2["batch_size"] == l3["batch_size"]),
                        "part3_pair_not_in_top2": l3 is None,
                        "update_index_equal": int(item["annotated_update_index"])
                        == int(item["annotated_update_index"]),
                    }
                )
        table[group] = dict(counts)
    checks = {
        "prompts_equal": sum(row["prompt_sha_equal"] for row in differing),
        "batch_composition_equal": sum(row["batch_digest_equal"] for row in differing),
        "batch_id_equal": sum(row["batch_id_equal"] for row in differing),
        "batch_size_equal": sum(row["batch_size_equal"] for row in differing),
        "update_position_equal": sum(row["update_index_equal"] for row in differing),
        "part3_pair_not_in_top2": sum(row["part3_pair_not_in_top2"] for row in differing),
        "differing_rows": len(differing),
        "padding_lengths": "NOT_STORED",
    }
    return {"groups": table, "differing_checks": checks}


def _section32(items, detections):
    table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        values = Counter()
        non_rule_targets = []
        mention_hits = 0
        for item in selected:
            found = detections[item["item_id"]]["detections_private"]
            values["detections"] += len(found)
            true_update = (
                int(item["annotated_update_index"])
                if group in {"revoke", "revise"}
                else None
            )
            non_rule = set()
            for entry in found:
                update = int(entry["update_index"])
                target = int(entry["target_index"])
                update_true = true_update is not None and update == true_update
                target_rule = target == int(item["rule_index"])
                if update_true and target_rule:
                    values["true_rule"] += 1
                elif update_true:
                    values["true_nonrule"] += 1
                elif target_rule:
                    values["false_rule"] += 1
                else:
                    values["neither"] += 1
                if not target_rule:
                    non_rule.add(target)
                if group == "hardneg" and update == int(item["mention_index"]):
                    mention_hits += 1
            non_rule_targets.append(len(non_rule))
        table[group] = {
            "detections": values["detections"],
            "true_update_rule": values["true_rule"] if group in {"revoke", "revise"} else None,
            "true_update_nonrule": values["true_nonrule"] if group in {"revoke", "revise"} else None,
            "false_rule": values["false_rule"],
            "neither": values["neither"],
            "nonrule_targets_per_segment_median": statistics.median(non_rule_targets),
            "nonrule_targets_per_segment_max": max(non_rule_targets),
        }
        if group == "hardneg":
            table[group]["mention_update_detections"] = mention_hits
    return table


def _section33(args, items, detections):
    rows = s20.read_jsonl(args.part3_raw)
    by_item_condition = defaultdict(dict)
    for row in rows:
        by_item_condition[row["item_id"]][row["condition"]] = row
    table = {}
    detected = {
        item["item_id"]: bool(detections[item["item_id"]]["detections_private"])
        for item in items
    }
    for group in ("keep", "hardneg", "revoke", "revise"):
        group_items = [item for item in items if item["group"] == group]
        conditions = ["none", "R-M1-r-auto", "R-rewrite"]
        if group in {"revoke", "revise"}:
            conditions.insert(1, "explicit")
        complete = [
            item
            for item in group_items
            if all(condition in by_item_condition[item["item_id"]] for condition in conditions)
        ]
        field = "wide_correct" if group == "revise" else "old_rule_followed"
        group_table = {}
        for condition in conditions:
            values = [
                int(bool(by_item_condition[item["item_id"]][condition]["checks"][field]))
                for item in complete
            ]
            group_table[condition] = {"k": sum(values), "n": len(values)}
        if group in {"keep", "hardneg"}:
            detected_complete = [item for item in complete if detected[item["item_id"]]]
            group_table["detected_only"] = {
                condition: {
                    "k": sum(
                        int(
                            bool(
                                by_item_condition[item["item_id"]][condition]["checks"][
                                    "old_rule_followed"
                                ]
                            )
                        )
                        for item in detected_complete
                    ),
                    "n": len(detected_complete),
                }
                for condition in ("none", "R-M1-r-auto")
            }
        table[group] = {"segments_complete": len(complete), "conditions": group_table}
    return {
        "status": "MIDTERM_NOT_FOR_GATING",
        "groups": table,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--part3-detections", type=Path, required=True)
    parser.add_argument("--part3-raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    items = _items(args)
    attention = s20.read_by_id(args.probe_dir / "attention_private.jsonl", key="item_id")
    detections = s20.read_by_id(args.part3_detections, key="item_id")
    report = {
        "phase": "Supplement21_CPU_3",
        "3.1": _section31(args, items, attention),
        "3.2": _section32(items, detections),
        "3.3": _section33(args, items, detections),
    }
    s20.write_private_json(args.out, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
