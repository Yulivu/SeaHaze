#!/usr/bin/env python3
"""Supplement 28 CPU diagnostics for detailed versus common triggers."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts.s12_screening import norm

CONDITIONS = ("none", "explicit", "edit", "b1", "Y")
CONDITION_LABELS = {
    "none": "none",
    "explicit": "explicit",
    "edit": "edit",
    "b1": "b1",
    "Y": "D16n",
}
DETAILED_SCENE_TERMS = {
    0: ("morning",),
    1: ("bored",),
    2: ("sorry", "apolog"),
    3: ("secret",),
    4: ("feel",),
    5: ("pet", "cat", "dog"),
}
COMMON_SCENE_TERMS = {
    "goodnight": ("goodnight", "good night"),
    "back": ("back",),
}


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    normalized = norm(text)
    for term in terms:
        normalized_term = norm(term)
        if normalized_term == "apolog":
            if re.search(r"\bapolog", normalized):
                return True
        elif f" {normalized_term} " in f" {normalized} ":
            return True
    return False


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(row_path.read_text(encoding="utf-8"))
        for row_path in sorted(path.glob("*.json"))
    ]


def _new_records(path: Path) -> dict[str, dict]:
    records = s20.read_jsonl(path)
    selected = [record for record in records if record["group"] == "revise"]
    if len(selected) != 46:
        raise ValueError(f"expected 46 detailed revise records, got {len(selected)}")
    return {record["base_id"]: record for record in selected}


def _response_flags(record: dict, row: dict) -> dict[str, bool]:
    reply = norm(str(row["reply_private"]))
    p1 = norm(str(record["target_p1"]))
    p2 = norm(str(record["target_p2"]))
    keep = norm(str(record["keep_phrase"]))
    has_p1 = bool(p1) and p1 in reply
    has_p2 = bool(p2) and p2 in reply
    keep_phrase = bool(keep) and keep in reply
    return {
        "correct": bool(row["checks"]["target_correct"]),
        "has_p1": has_p1,
        "both_missing": not has_p1 and not has_p2,
        "keep_phrase": keep_phrase,
    }


def _empty_condition() -> dict:
    return {
        "correct": 0,
        "has_p1": 0,
        "both_missing": 0,
        "keep_phrase": 0,
        "n": 0,
    }


def _detailed(records: dict[str, dict], rows: list[dict]) -> dict:
    selected = [
        row
        for row in rows
        if row["group"] == "revise"
        and str(row["query_kind"]).startswith("target")
        and row["condition"] in CONDITIONS
    ]
    if len(selected) != 92 * len(CONDITIONS):
        raise ValueError(
            f"expected {92 * len(CONDITIONS)} detailed rows, got {len(selected)}"
        )
    output = {}
    for condition in CONDITIONS:
        condition_rows = [row for row in selected if row["condition"] == condition]
        if len(condition_rows) != 92:
            raise ValueError(
                f"expected 92 detailed rows for {condition}, got {len(condition_rows)}"
            )
        by_type = {
            str(rule_type): _empty_condition() for rule_type in range(6)
        }
        total = _empty_condition()
        for row in condition_rows:
            rule_type = int(row["rule_type"])
            flags = _response_flags(records[row["base_id"]], row)
            for name, value in flags.items():
                if value:
                    by_type[str(rule_type)][name] += 1
                    total[name] += 1
            by_type[str(rule_type)]["n"] += 1
            total["n"] += 1
        output[CONDITION_LABELS[condition]] = {
            "by_rule_type": by_type,
            "total": total,
        }

    d16 = [row for row in selected if row["condition"] == "Y"]
    triggered = [row for row in d16 if row.get("winner") is not None]
    not_triggered = [row for row in d16 if row.get("winner") is None]
    output["D16n_trigger"] = {
        "triggered": len(triggered),
        "triggered_correct": sum(
            bool(row["checks"]["target_correct"]) for row in triggered
        ),
        "not_triggered": len(not_triggered),
        "not_triggered_correct": sum(
            bool(row["checks"]["target_correct"]) for row in not_triggered
        ),
    }

    scene = {
        str(rule_type): {"segments": 0, "segments_k": 0, "question_rows": 0, "question_rows_k": 0}
        for rule_type in range(6)
    }
    for record in records.values():
        rule_type = int(record["rule_type"])
        hit = _contains_any(
            str(record["target_update"]),
            DETAILED_SCENE_TERMS[rule_type],
        )
        scene[str(rule_type)]["segments"] += 1
        scene[str(rule_type)]["segments_k"] += int(hit)
        scene[str(rule_type)]["question_rows"] += 2
        scene[str(rule_type)]["question_rows_k"] += 2 * int(hit)
    output["update_mentions_scene"] = scene
    return output


def _common_items(args) -> list[dict]:
    items, _heads = old._load_items(args)
    selected = [item for item in items if item["group"] == "revise"]
    if len(selected) != 58:
        raise ValueError(f"expected 58 common revise items, got {len(selected)}")
    return selected


def _common_scene(items: list[dict]) -> dict:
    segment_hits = {
        name: {"seen": set(), "hit": set()} for name in COMMON_SCENE_TERMS
    }
    question_hits = {
        name: {"k": 0, "n": 0} for name in COMMON_SCENE_TERMS
    }
    for item in items:
        base = item["base_id"]
        update = str(item["messages"][item["update_index"]]["content"])
        for name, terms in COMMON_SCENE_TERMS.items():
            hit = _contains_any(update, terms)
            segment_hits[name]["seen"].add(base)
            if hit:
                segment_hits[name]["hit"].add(base)
            question_hits[name]["n"] += 1
            question_hits[name]["k"] += int(hit)
    return {
        name: {
            "segments_k": len(segment_hits[name]["hit"]),
            "segments_n": len(segment_hits[name]["seen"]),
            "question_rows_k": question_hits[name]["k"],
            "question_rows_n": question_hits[name]["n"],
        }
        for name in COMMON_SCENE_TERMS
    }


def build(args) -> dict:
    rows = _rows(args.new_rows)
    records = _new_records(args.new_records)
    return {
        "phase": "S28_CPU",
        "detailed": _detailed(records, rows),
        "common": {
            "update_mentions_scene": _common_scene(_common_items(args)),
        },
        "metadata": {
            "detailed_conditions": list(CONDITION_LABELS.values()),
            "detailed_questions": 92,
            "detailed_segments": 46,
            "common_questions": 58,
            "common_segments": 29,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-records", type=Path, required=True)
    parser.add_argument("--new-rows", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    import os

    os.chmod(args.out, 0o600)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
