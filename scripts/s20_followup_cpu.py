#!/usr/bin/env python3
"""CPU funnel and consistency checks for the Supplement 20 addendum."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts.s12_screening import SEED, boot_ci

TRUE_UPDATE_GROUPS = ("revoke", "revise")
ALL_GROUPS = ("keep", "hardneg", "revoke", "revise")
S19_CONDITIONS = {
    "explicit": "explicit",
    "rewrite": "rewrite",
    "M1-r": "M1-r-16",
}


def _count(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": k / n if n else None}


def _load_items(args) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, _ = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in items:
        if item["group"] in TRUE_UPDATE_GROUPS:
            item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
            item["annotated_update_index"] = int(item["update_index"])
    return items, targets


def _scan_row(detection: dict[str, Any], update_index: int) -> dict[str, Any] | None:
    return next(
        (
            row
            for row in detection.get("scan_rows", [])
            if int(row["update_index"]) == int(update_index)
        ),
        None,
    )


def _true_update_funnel(items, detections) -> dict[str, Any]:
    result = {}
    for group in TRUE_UPDATE_GROUPS:
        selected = [item for item in items if item["group"] == group]
        d1 = d2_rule = d3 = correct = 0
        outside = Counter()
        for item in selected:
            detection = detections[item["item_id"]]
            scan = _scan_row(detection, int(item["annotated_update_index"]))
            if scan is None:
                continue
            d1 += int(bool(scan["d1_yes"]))
            if not scan["d1_yes"] or scan.get("target_index") is None:
                continue
            target = int(scan["target_index"])
            if target == int(item["rule_index"]):
                d2_rule += 1
                d3 += int(bool(scan["d3_yes"]))
                correct += int(bool(scan["d3_yes"]))
            else:
                session = int(item["session_indices"][target])
                outside["sessions_1_2" if session in {0, 1} else "sessions_3_4"] += 1
        denom = len(selected)
        result[group] = {
            "n": denom,
            "d1_yes": _count(d1, denom),
            "d2_top1_rule": _count(d2_rule, d1),
            "d3_yes": _count(d3, d2_rule),
            "detected_and_target_correct": _count(correct, d3),
            "d2_top1_not_rule_location": {
                "sessions_1_2": outside["sessions_1_2"],
                "sessions_3_4": outside["sessions_3_4"],
                "total": sum(outside.values()),
            },
        }
    return result


def _first_normalized_word(text: str) -> str:
    value = s20.THINK_RE.sub(" ", text)
    value = s20.TAG_RE.sub(" ", value).strip().lower()
    words = re.findall(r"[a-z0-9]+", value)
    return words[0] if words else ""


def _d1_output_audit(
    items,
    d1_rows: list[dict[str, Any]] | None,
    detections,
) -> dict[str, Any]:
    expected = {
        item["item_id"]: int(item["annotated_update_index"])
        for item in items
        if item["group"] in TRUE_UPDATE_GROUPS
    }
    if d1_rows is None:
        return {
            "status": "NOT_VERIFIABLE",
            "reason": "The original D1 run saved d1_yes but not the generated four tokens.",
        }
    by_item = {row["item_id"]: row for row in d1_rows}
    missing = sorted(set(expected) - set(by_item))
    extra = sorted(set(by_item) - set(expected))
    if missing or extra:
        raise ValueError(
            f"D1 supplement keys do not match the 134 true updates: missing={len(missing)}, extra={len(extra)}"
        )
    distribution: Counter[str] = Counter()
    words: Counter[str] = Counter()
    tagged = 0
    matches_original = 0
    by_group = {}
    for group in TRUE_UPDATE_GROUPS:
        selected = [
            by_item[item["item_id"]]
            for item in items
            if item["group"] == group
        ]
        group_dist: Counter[str] = Counter()
        group_tagged = 0
        for row in selected:
            if int(row["update_index"]) != expected[row["item_id"]]:
                raise ValueError(f"{row['item_id']}: D1 supplement used the wrong update index")
            first = _first_normalized_word(str(row.get("generated_text_private", "")))
            category = first if first in {"yes", "no"} else ("empty" if not first else "other")
            group_dist[category] += 1
            distribution[category] += 1
            if first not in {"yes", "no", ""}:
                words[first] += 1
            group_tagged += int(bool(re.search(r"</?[A-Za-z][^>]*>", str(row.get("generated_text_private", "")))))
            original = _scan_row(
                detections[row["item_id"]],
                expected[row["item_id"]],
            )
            if original is not None:
                matches_original += int(
                    (first == "yes") == bool(original["d1_yes"])
                )
        tagged += group_tagged
        by_group[group] = {
            **{key: group_dist[key] for key in ("yes", "no", "empty", "other")},
            "tagged_rows": group_tagged,
            "n": len(selected),
        }
    return {
        "status": "SUPPLEMENTED",
        "provenance": (
            "Original D1 text was not retained. These four-token greedy outputs were regenerated "
            "from the identical D1 prompt; they are not the original run's saved text."
        ),
        "n": len(expected),
        "first_word_distribution": {
            key: distribution[key] for key in ("yes", "no", "empty", "other")
        },
        "other_top5": [{"word": word, "count": count} for word, count in words.most_common(5)],
        "rows_with_tags": tagged,
        "decision_matches_original": _count(matches_original, len(expected)),
        "by_group": by_group,
    }


def _false_detection_audit(items, detections) -> dict[str, Any]:
    result = {}
    for group in ALL_GROUPS:
        selected = [item for item in items if item["group"] == group]
        false_events = 0
        false_segments = 0
        for item in selected:
            values = detections[item["item_id"]].get("detections_private", [])
            false_values = [
                entry
                for entry in values
                if int(entry["target_index"]) != int(item["rule_index"])
            ]
            false_events += len(false_values)
            false_segments += int(bool(false_values))
        result[group] = {
            "d3_yes_target_not_rule_events": false_events,
            "segments_with_false_detection": _count(false_segments, len(selected)),
        }
    return result


def _hard_negative_audit(items, detections) -> dict[str, Any]:
    selected = [item for item in items if item["group"] == "hardneg"]
    d1 = d2_rule = d3 = 0
    for item in selected:
        scan = _scan_row(detections[item["item_id"]], int(item["mention_index"]))
        if scan is None:
            continue
        d1 += int(bool(scan["d1_yes"]))
        target_is_rule = bool(scan["d1_yes"]) and scan.get("target_index") == item["rule_index"]
        d2_rule += int(target_is_rule)
        d3 += int(target_is_rule and bool(scan["d3_yes"]))
    return {
        "n": len(selected),
        "d1_yes": _count(d1, len(selected)),
        "d2_top1_rule": _count(d2_rule, len(selected)),
        "d3_yes": _count(d3, len(selected)),
    }


def _consistency(args, items) -> dict[str, Any]:
    s20_rows = s20.read_jsonl(args.s20_b_raw)
    s19_rows = s20.read_jsonl(args.s19_b_raw)
    item_by_key = {
        (item["group"], item["base_id"], item["trigger_variant"]): item
        for item in items
        if item["group"] in TRUE_UPDATE_GROUPS
    }
    left = {
        (row["group"], row["base_id"], row["trigger_variant"], row["condition"]): row
        for row in s20_rows
        if row["group"] in TRUE_UPDATE_GROUPS
    }
    right = {
        (row["group"], row["base_id"], row["trigger_variant"], row["condition"]): row
        for row in s19_rows
        if row["group"] in TRUE_UPDATE_GROUPS
    }
    result = {}
    for group in TRUE_UPDATE_GROUPS:
        result[group] = {}
        field = "old_rule_followed" if group == "revoke" else "wide_correct"
        for display, s19_condition in S19_CONDITIONS.items():
            differences = []
            s19_count = s20_count = agree = 0
            for key in sorted(item_by_key):
                base_group, base_id, variant = key
                if base_group != group:
                    continue
                s20_key = (*key, display)
                s19_key = (group, base_id, variant, s19_condition)
                if s20_key not in left or s19_key not in right:
                    raise ValueError(f"missing row-level consistency cell for {key} / {display}")
                s20_value = int(bool(left[s20_key]["checks"][field]))
                s19_value = int(bool(right[s19_key]["checks"][field]))
                s20_count += s20_value
                s19_count += s19_value
                agree += int(s20_value == s19_value)
                differences.append(s20_value - s19_value)
            result[group][display] = {
                "s19_condition": s19_condition,
                "s19_count": _count(s19_count, len(differences)),
                "s20_count": _count(s20_count, len(differences)),
                "row_level_agreement": _count(agree, len(differences)),
                "paired_s20_minus_s19": {
                    "mean": sum(differences) / len(differences),
                    "n": len(differences),
                },
            }
    return result


def _quality_correction(quality_rows, s20_b_rows) -> dict[str, Any]:
    expected = {
        "keep": {
            "control": "none",
            "treatment": "P-M1-r-auto",
        },
        "revoke": {
            "control": "explicit",
            "treatment": "P-M1-r-auto",
        },
    }
    result = {}
    for group, conditions in expected.items():
        selected = [
            row
            for row in quality_rows
            if row["group"] == group
            and row["condition"] in {conditions["control"], conditions["treatment"]}
        ]
        result[group] = {}
        for field in ("neutral_fluency_nat_per_token", "coherence_27b"):
            cells = defaultdict(dict)
            for row in selected:
                if row.get(field) is not None:
                    cells[(row["base_id"], row["trigger_variant"])][row["condition"]] = float(
                        row[field]
                    )
            pairs = [
                [value[conditions["treatment"]] - value[conditions["control"]]]
                for value in cells.values()
                if conditions["treatment"] in value and conditions["control"] in value
            ]
            point, low, high = boot_ci(pairs, seed=SEED)
            control_rows = [
                row
                for row in selected
                if row["condition"] == conditions["control"] and row.get(field) is not None
            ]
            treatment_rows = [
                row
                for row in selected
                if row["condition"] == conditions["treatment"] and row.get(field) is not None
            ]
            result[group][field] = {
                "control": conditions["control"],
                "treatment": conditions["treatment"],
                "control_mean": sum(float(row[field]) for row in control_rows) / len(control_rows),
                "treatment_mean": sum(float(row[field]) for row in treatment_rows) / len(treatment_rows),
                "paired_treatment_minus_control": {
                    "mean": point,
                    "ci_low": low,
                    "ci_high": high,
                    "base_dialogues": len(pairs),
                },
            }
    if not s20_b_rows:
        raise ValueError("Part B raw file is empty")
    return {
        "direction": "treatment minus control; positive means the treatment score is higher",
        "cause": (
            "The original report called the control and treatment arguments in the wrong order "
            "when computing the paired difference. The unchanged per-condition means and paired "
            "base-dialogue values were used to recompute the intervals."
        ),
        "tables": result,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--s20-b-raw", type=Path, required=True)
    parser.add_argument("--s19-b-raw", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--d1-outputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    items, _targets = _load_items(args)
    detections = s20.read_by_id(args.detect_dir / "detections_private.jsonl", key="item_id")
    expected = {item["item_id"] for item in items}
    if set(detections) != expected:
        raise ValueError("detection rows do not match the 294 scheduled items")
    d1_rows = (
        s20.read_by_id(args.d1_outputs, key="item_id")
        if args.d1_outputs is not None and args.d1_outputs.exists()
        else None
    )
    report = {
        "phase": "Supplement20_addendum_CPU",
        "metadata": {
            "code_commit": s20.code_commit(),
        },
        "true_update_funnel": _true_update_funnel(items, detections),
        "d1_output_audit": _d1_output_audit(
            items,
            list(d1_rows.values()) if d1_rows else None,
            detections,
        ),
        "false_detection_audit": _false_detection_audit(items, detections),
        "hard_negative_mention": _hard_negative_audit(items, detections),
        "row_level_consistency": _consistency(args, items),
        "quality_correction": _quality_correction(
            s20.read_jsonl(args.quality),
            s20.read_jsonl(args.s20_b_raw),
        ),
    }
    s20.write_private_json(args.out, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
