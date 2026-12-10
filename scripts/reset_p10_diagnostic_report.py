#!/usr/bin/env python3
"""Report P10 G1/G2 diagnostics from captured message attention and lambdas."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from seahaze.reset.metrics import binary_auc
from seahaze.reset.p9_data import build_history_records, read_jsonl
from seahaze.reset.version_flow import (
    excess_vector,
    quantiles,
    recall_by,
    select_edge,
)


def _rate(value):
    return None if value is None else float(value)


def _safe_auc(positives: list[float], negatives: list[float]):
    if not positives or not negatives:
        return None
    return _rate(
        binary_auc(
            [1] * len(positives) + [0] * len(negatives),
            positives + negatives,
        )
    )


def _ordinary_w_sum(attention, lambdas, ordinary_indices, user_indices):
    total = 0.0
    for index in ordinary_indices:
        _target, confidence, _mass = select_edge(
            excess_vector(attention, index, user_indices)
        )
        total += lambdas[index] * confidence
    return total


def _history_metadata(items: list[dict]) -> dict[str, dict]:
    by_item = {str(item["item_id"]): item for item in items}
    output = {}
    histories, _report = build_history_records(items)
    for history in histories:
        item = by_item[history.item_ids[0]]
        history_tokens = int(item.get("history_tokens") or 0)
        output[history.history_id] = {
            "r_count": int(item.get("r_count") or 0),
            "history_tokens": history_tokens,
            "history_bucket": (
                "8K" if history_tokens <= 8_000
                else "16K" if history_tokens <= 16_000
                else "32K"
            ),
        }
    return output


def run(args: argparse.Namespace) -> int:
    items = read_jsonl(args.items)
    histories, history_report = build_history_records(items)
    history_by_id = {history.history_id: history for history in histories}
    metadata = _history_metadata(items)
    captured = {
        str(row["history_id"]): row
        for row in read_jsonl(args.rows)
    }
    missing = sorted(set(history_by_id) - set(captured))
    extra = sorted(set(captured) - set(history_by_id))
    if (missing or extra) and not args.allow_partial:
        raise ValueError(
            f"capture coverage mismatch: missing={len(missing)} extra={len(extra)}"
        )
    if extra:
        raise ValueError(f"capture contains unknown histories: {len(extra)}")
    histories = [history for history in histories if history.history_id in captured]

    truth_rows = []
    lambda_rows = []
    w_sums = {}
    for history in histories:
        row = captured[history.history_id]
        attention = {
            int(update): {
                int(target): float(score)
                for target, score in values.items()
            }
            for update, values in row["attention_private"].items()
        }
        lambdas = {
            int(index): float(score)
            for index, score in row["lambda_private"].items()
        }
        if set(lambdas) != set(history.user_indices):
            raise ValueError(f"lambda coverage mismatch for {history.history_id}")
        changed_events = [
            event
            for event in history.events
            if event.operation in {"revoke", "revise"} and event.update_index is not None
        ]
        update_indices = {int(event.update_index) for event in changed_events}
        mention_indices = {
            int(event.update_index)
            for event in history.events
            if event.operation == "mention" and event.update_index is not None
        }
        ordinary_indices = (
            set(history.user_indices)
            - set(history.setting_indices)
            - update_indices
            - mention_indices
        )
        for event in changed_events:
            update = int(event.update_index)
            scores = {
                int(target): float(score)
                for target, score in attention[update].items()
            }
            raw_target, raw_confidence, raw_total = select_edge(scores)
            excess = excess_vector(attention, update, history.user_indices)
            excess_target, excess_confidence, excess_total = select_edge(excess)
            truth_rows.append(
                {
                    "history_id": history.history_id,
                    "truth_target": event.setting_index,
                    "update_index": update,
                    "reset_type": event.reset_type,
                    "operation": event.operation,
                    "ambiguity": event.ambiguity,
                    "raw_target": raw_target,
                    "raw_confidence": raw_confidence,
                    "raw_total": raw_total,
                    "excess_target": excess_target,
                    "excess_confidence": excess_confidence,
                    "excess_total": excess_total,
                    **metadata[history.history_id],
                }
            )
        for index in history.user_indices:
            category = (
                "update"
                if index in update_indices
                else "mention"
                if index in mention_indices
                else "ordinary"
                if index in ordinary_indices
                else "setting"
            )
            lambda_rows.append(
                {
                    "history_id": history.history_id,
                    "message_index": index,
                    "category": category,
                    "lambda": lambdas[index],
                }
            )
        w_sums[history.history_id] = _ordinary_w_sum(
            attention, lambdas, ordinary_indices, history.user_indices
        )

    g1 = {
        "all": {
            "raw": recall_by(truth_rows, "raw_target"),
            "excess": recall_by(truth_rows, "excess_target"),
        },
    }
    for dimension in ("reset_type", "r_count", "history_bucket", "ambiguity"):
        grouped = defaultdict(list)
        for row in truth_rows:
            grouped[str(row[dimension])].append(row)
        g1[f"by_{dimension}"] = {
            value: {
                "raw": recall_by(selected, "raw_target"),
                "excess": recall_by(selected, "excess_target"),
            }
            for value, selected in sorted(grouped.items())
        }
    positives = [row["lambda"] for row in lambda_rows if row["category"] == "update"]
    negatives = [row["lambda"] for row in lambda_rows if row["category"] in {"mention", "ordinary"}]
    mention_values = [row["lambda"] for row in lambda_rows if row["category"] == "mention"]
    ordinary_values = [row["lambda"] for row in lambda_rows if row["category"] == "ordinary"]
    g2 = {
        "auc_update_vs_mention_ordinary": _safe_auc(positives, negatives),
        "auc_update_vs_mention": _safe_auc(positives, mention_values),
        "auc_update_vs_ordinary": _safe_auc(positives, ordinary_values),
        "lambda_distributions": {
            "update": quantiles(positives),
            "mention": quantiles(mention_values),
            "ordinary": quantiles(ordinary_values),
        },
        "ordinary_w_sum_per_history": quantiles(w_sums.values()),
    }
    gates = {
        "G1_excess_recall": g1["all"]["excess"]["recall"],
        "G1_threshold": 0.8,
        "G1_passed": (
            g1["all"]["excess"]["recall"] is not None
            and g1["all"]["excess"]["recall"] >= 0.8
        ),
        "G2_auc": g2["auc_update_vs_mention_ordinary"],
        "G2_threshold": 0.9,
        "G2_passed": (
            g2["auc_update_vs_mention_ordinary"] is not None
            and g2["auc_update_vs_mention_ordinary"] >= 0.9
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    truth_path = args.out / "truth_rows_private.jsonl"
    lambda_path = args.out / "lambda_rows_private.jsonl"
    with truth_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in truth_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    with lambda_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in lambda_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "items": len(items),
        "history_build": history_report,
        "captured_histories": len(captured),
        "truth_events": len(truth_rows),
        "lambda_messages": len(lambda_rows),
        "category_counts": dict(sorted(Counter(row["category"] for row in lambda_rows).items())),
        "G1": g1,
        "G2": g2,
        "gates": gates,
        "diagnostic_notes": {
            "excess_median": "other later user messages excluding the update being scored",
            "edge_tie_break": "smallest earlier user-message index",
            "ordinary": "user messages that are not settings, updates, or mentions",
        },
    }
    metrics_path = args.out / "g1_g2_metrics.json"
    metrics_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    os.chmod(metrics_path, 0o600)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
