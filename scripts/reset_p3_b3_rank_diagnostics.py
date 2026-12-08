#!/usr/bin/env python3
"""P3 B3 rank and score diagnostics for saved detectors."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scripts.reset_p3_pair_detector import _histories


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _truth(item):
    return {
        (int(event["setting_message_index"]), int(event["update_message_index"]))
        for event in item.get("event_positions", [])
        if event.get("setting_message_index") is not None
        and event.get("update_message_index") is not None
    }


def _detected_pairs(row):
    if "pairs_private" in row:
        return {(int(target), int(update)) for target, update in row["pairs_private"]}
    return {
        (int(entry["target_index"]), int(entry["update_index"]))
        for entry in row.get("detections_private", [])
    }


def _quantiles(values):
    values = sorted(float(value) for value in values)
    if not values:
        return {"n": 0}

    def pick(q):
        return values[min(len(values) - 1, int(q * (len(values) - 1)))]

    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p10": pick(0.10),
        "p90": pick(0.90),
        "min": values[0],
        "max": values[-1],
    }


def _rank_bins(ranks):
    present = [rank for rank in ranks if rank is not None]
    return {
        "n": len(ranks),
        "top1": sum(rank == 1 for rank in present),
        "top4": sum(rank <= 4 for rank in present),
        "top8": sum(rank <= 8 for rank in present),
        "top16": sum(rank <= 16 for rank in present),
        "top24": sum(rank <= 24 for rank in present),
        "untop24": sum(rank > 24 for rank in present),
        "not_found": ranks.count(None),
        "quantiles": _quantiles(present),
    }


def _recall_by_ambiguity(items, detected):
    output = {}
    for ambiguity in ("L0", "L1", "L2", "L3"):
        selected = [
            item
            for item in items
            if item["operation"] in {"revoke", "revise"} and item["ambiguity"] == ambiguity
        ]
        truth = sum(len(_truth(item)) for item in selected)
        exact = sum(len(_truth(item) & detected.get(item["item_id"], set())) for item in selected)
        update_truth = sum(len({update for _target, update in _truth(item)}) for item in selected)
        update_hit = sum(
            len(
                {update for _target, update in _truth(item)}
                & {update for _target, update in detected.get(item["item_id"], set())}
            )
            for item in selected
        )
        output[ambiguity] = {
            "items": len(selected),
            "truth_pairs": truth,
            "exact_pair_recall": exact / truth if truth else None,
            "update_only_pair_recall": update_hit / update_truth if update_truth else None,
        }
    twins = [
        item
        for item in items
        if item.get("twin_of") and item.get("ambiguity") == "L0"
    ]
    truth = sum(len(_truth(item)) for item in twins)
    exact = sum(len(_truth(item) & detected.get(item["item_id"], set())) for item in twins)
    update_truth = sum(len({update for _target, update in _truth(item)}) for item in twins)
    update_hit = sum(
        len(
            {update for _target, update in _truth(item)}
            & {update for _target, update in detected.get(item["item_id"], set())}
        )
        for item in twins
    )
    output["L0_twins"] = {
        "items": len(twins),
        "truth_pairs": truth,
        "exact_pair_recall": exact / truth if truth else None,
        "update_only_pair_recall": update_hit / update_truth if update_truth else None,
    }
    return output


def _stage_a_ranks(items, histories, item_history, stage_a):
    by_history = defaultdict(list)
    for row in stage_a.values():
        by_history[row["history_id"]].append(row)
    rank_lookup = {}
    for history_id, rows in by_history.items():
        ordered = sorted(rows, key=lambda row: (-float(row["score"]), int(row["message_index"])))
        rank_lookup[history_id] = {
            int(row["message_index"]): rank
            for rank, row in enumerate(ordered, start=1)
        }
    ranks = []
    for item in items:
        if item["operation"] not in {"revoke", "revise"}:
            continue
        history_id = item_history[item["item_id"]]
        for _setting, update in _truth(item):
            ranks.append(rank_lookup.get(history_id, {}).get(update))
    return _rank_bins(ranks)


def _score_rank_diagnostics(items, score_rows):
    by_item_setting = defaultdict(list)
    for row in score_rows:
        by_item_setting[(row["item_id"], int(row["target_index"]))].append(row)
    ranks = []
    true_scores = []
    false_scores = []
    for item in items:
        if item["operation"] not in {"revoke", "revise"}:
            continue
        truth = _truth(item)
        for setting, update in truth:
            rows = by_item_setting.get((item["item_id"], setting), [])
            selected = next(
                (row for row in rows if int(row["update_index"]) == update),
                None,
            )
            if selected is None:
                ranks.append(None)
            else:
                ranks.append(
                    1
                    + sum(
                        float(row["s"]) > float(selected["s"])
                        for row in rows
                    )
                )
                true_scores.append(float(selected["s"]))
        for row in by_item_setting:
            if row[0] != item["item_id"]:
                continue
            for candidate in by_item_setting[row]:
                pair = (int(candidate["target_index"]), int(candidate["update_index"]))
                if pair not in truth:
                    false_scores.append(float(candidate["s"]))
    return {
        "rank": _rank_bins(ranks),
        "true_score_distribution": _quantiles(true_scores),
        "false_score_distribution": _quantiles(false_scores),
    }


def _pair_detector_score_rank(items, histories, item_history, stage_b):
    truth_by_history = defaultdict(set)
    for item in items:
        truth_by_history[item_history[item["item_id"]]] |= _truth(item)
    by_history_setting = defaultdict(list)
    for row in stage_b.values():
        by_history_setting[(row["history_id"], int(row["setting_index"]))].append(row)
    ranks = []
    true_scores = []
    false_scores = []
    for history_id, truth in truth_by_history.items():
        for setting, update in truth:
            rows = by_history_setting.get((history_id, setting), [])
            selected = next(
                (row for row in rows if int(row["update_index"]) == update),
                None,
            )
            if selected is None:
                ranks.append(None)
            else:
                ranks.append(1 + sum(float(row["score"]) > float(selected["score"]) for row in rows))
                true_scores.append(float(selected["score"]))
        for (candidate_history, _setting), rows in by_history_setting.items():
            if candidate_history != history_id:
                continue
            for row in rows:
                if (int(row["setting_index"]), int(row["update_index"])) not in truth:
                    false_scores.append(float(row["score"]))
    return {
        "rank": _rank_bins(ranks),
        "true_score_distribution": _quantiles(true_scores),
        "false_score_distribution": _quantiles(false_scores),
    }


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    histories, item_history = _histories(items)
    stage_a = {
        (row["history_id"], int(row["message_index"])): row
        for row in _read_jsonl(args.stage_a)
    }
    stage_b = {
        (row["history_id"], int(row["setting_index"]), int(row["update_index"])): row
        for row in _read_jsonl(args.stage_b)
    }
    detector_rows = {
        "pair_detector": _read_jsonl(args.pair_detections),
        "d1_k2": [
            item
            for path in args.d1_detections
            for item in _read_jsonl(path)
        ],
        "d1_k4": _read_jsonl(args.k4_detections),
        "d1_k8": _read_jsonl(args.k8_detections),
    }
    report = {
        "stage_a_update_rank": _stage_a_ranks(items, histories, item_history, stage_a),
        "detectors": {},
    }
    for name, rows in detector_rows.items():
        detected = {
            row["item_id"]: _detected_pairs(row)
            for row in rows
        }
        report["detectors"][name] = {"recall_by_ambiguity": _recall_by_ambiguity(items, detected)}
    report["detectors"]["pair_detector"].update(
        _pair_detector_score_rank(items, histories, item_history, stage_b)
    )
    for name, path in (
        ("d1_k2", args.d1_scores),
        ("d1_k4", args.k4_scores),
        ("d1_k8", args.k8_scores),
    ):
        report["detectors"][name].update(
            _score_rank_diagnostics(items, _read_jsonl(path))
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--stage-a", type=Path, required=True)
    parser.add_argument("--stage-b", type=Path, required=True)
    parser.add_argument("--pair-detections", type=Path, required=True)
    parser.add_argument("--d1-detections", type=Path, nargs="+", required=True)
    parser.add_argument("--k4-detections", type=Path, required=True)
    parser.add_argument("--k8-detections", type=Path, required=True)
    parser.add_argument("--d1-scores", type=Path, required=True)
    parser.add_argument("--k4-scores", type=Path, required=True)
    parser.add_argument("--k8-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
