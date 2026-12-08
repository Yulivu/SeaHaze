#!/usr/bin/env python3
"""P3 B2: re-pair saved stage-A/B scores with top-m and mutual-best filters."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from scripts.reset_p3_pair_detector import _histories, _metrics, _metrics_by


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _top_update_indices(stage_a, history_id, m):
    values = [
        row
        for (candidate_history, _message_index), row in stage_a.items()
        if candidate_history == history_id
    ]
    values.sort(key=lambda row: (-float(row["score"]), int(row["message_index"])))
    return {int(row["message_index"]) for row in values[:m]}


def _select_pairs(stage_b, history_id, allowed_updates, threshold, mutual):
    rows = [
        row
        for (candidate_history, _setting, update_index), row in stage_b.items()
        if candidate_history == history_id and update_index in allowed_updates
    ]
    by_setting = defaultdict(list)
    by_update = defaultdict(list)
    for row in rows:
        by_setting[int(row["setting_index"])].append(row)
        by_update[int(row["update_index"])].append(row)
    best_by_setting = {
        setting: max(
            values,
            key=lambda row: (float(row["score"]), -int(row["update_index"])),
        )
        for setting, values in by_setting.items()
    }
    best_by_update = {
        update: max(
            values,
            key=lambda row: (float(row["score"]), -int(row["setting_index"])),
        )
        for update, values in by_update.items()
    }
    output = set()
    for setting, row in best_by_setting.items():
        update = int(row["update_index"])
        if float(row["score"]) <= threshold:
            continue
        if mutual:
            reverse = best_by_update[update]
            if int(reverse["setting_index"]) != setting:
                continue
        output.add((setting, update))
    return output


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
    report = {
        "stage_a_messages": len(stage_a),
        "stage_b_pairs": len(stage_b),
        "threshold": args.threshold,
        "combinations": {},
        "gate": {"recall": 0.5, "precision": 0.3, "passed": []},
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    for m in args.m_values:
        allowed = {
            history["history_id"]: _top_update_indices(stage_a, history["history_id"], m)
            for history in histories
        }
        for mutual in (False, True):
            label = f"m{m}-mutual-{'on' if mutual else 'off'}"
            pairs_by_history = {
                history["history_id"]: _select_pairs(
                    stage_b,
                    history["history_id"],
                    allowed[history["history_id"]],
                    args.threshold,
                    mutual,
                )
                for history in histories
            }
            pairs_by_item = {
                item["item_id"]: pairs_by_history[item_history[item["item_id"]]]
                for item in items
            }
            metrics = {
                **_metrics(items, pairs_by_item),
                "by_type": _metrics_by(items, pairs_by_item, "reset_type"),
            }
            passed = (
                metrics["exact_pair_recall"] is not None
                and metrics["pair_precision"] is not None
                and metrics["exact_pair_recall"] >= 0.5
                and metrics["pair_precision"] >= 0.3
            )
            metrics["gate_passed"] = passed
            report["combinations"][label] = metrics
            if passed:
                report["gate"]["passed"].append(label)
                path = args.out / f"pairs_{label}_private.jsonl"
                with path.open("w", encoding="utf-8") as handle:
                    os.chmod(handle.name, 0o600)
                    for item in items:
                        handle.write(
                            json.dumps(
                                {
                                    "item_id": item["item_id"],
                                    "pairs_private": sorted(
                                        pairs_by_item.get(item["item_id"], set())
                                    ),
                                },
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
    (args.out / "pair_repair_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--stage-a", type=Path, required=True)
    parser.add_argument("--stage-b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--m-values", type=int, nargs="+", default=(16, 24))
    parser.add_argument("--threshold", type=float, default=-2.0)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
