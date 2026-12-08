#!/usr/bin/env python3
"""Diagnose Q2 update-index recall and message-numbering consistency."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pairs(row: dict[str, Any], key: str) -> set[tuple[int, int]]:
    return {(int(target), int(update)) for target, update in row.get(key, [])}


def _event_truth(item: dict[str, Any]) -> set[tuple[int, int]]:
    output = set()
    for event in item.get("event_positions", []):
        target = event.get("setting_message_index")
        update = event.get("update_message_index")
        if target is not None and update is not None:
            output.add((int(target), int(update)))
    return output


def _changed(row: dict[str, Any]) -> bool:
    return row.get("operation") in {"revoke", "revise"} and bool(_pairs(row, "truth_pairs_private"))


def _update_recall(rows: list[dict[str, Any]], key: str) -> dict[str, float | int | None]:
    eligible = [row for row in rows if _changed(row)]
    truth_total = 0
    matched_total = 0
    predicted_total = 0
    rows_with_match = 0
    rows_with_all_updates = 0
    any_prediction = 0
    wrong_target_same_update = 0
    for row in eligible:
        truth_pairs = _pairs(row, "truth_pairs_private")
        predicted = _pairs(row, key)
        truth_updates = {update for _target, update in truth_pairs}
        predicted_updates = {update for _target, update in predicted}
        matched = truth_updates & predicted_updates
        truth_total += len(truth_updates)
        matched_total += len(matched)
        predicted_total += len(predicted_updates)
        rows_with_match += bool(matched)
        rows_with_all_updates += truth_updates <= predicted_updates
        any_prediction += bool(predicted)
        wrong_target_same_update += bool(matched and not (truth_pairs & predicted))
    return {
        "items": len(eligible),
        "items_with_truth_updates": len(eligible),
        "truth_unique_updates": truth_total,
        "predicted_unique_updates": predicted_total,
        "update_only_pair_recall": matched_total / truth_total if truth_total else None,
        "update_only_item_recall": rows_with_match / len(eligible) if eligible else None,
        "all_updates_item_recall": rows_with_all_updates / len(eligible) if eligible else None,
        "any_prediction_rate": any_prediction / len(eligible) if eligible else None,
        "wrong_target_same_update_items": wrong_target_same_update,
    }


def _exact_recall(rows: list[dict[str, Any]], key: str) -> dict[str, float | int | None]:
    eligible = [row for row in rows if _changed(row)]
    truth = sum(len(_pairs(row, "truth_pairs_private")) for row in eligible)
    matched = sum(
        len(_pairs(row, "truth_pairs_private") & _pairs(row, key))
        for row in eligible
    )
    return {
        "truth_pairs": truth,
        "matched_pairs": matched,
        "exact_pair_recall": matched / truth if truth else None,
    }


def _numbering(items: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {item["item_id"]: item for item in items}
    truth_consistent = 0
    matched_items = 0
    truth_invalid = 0
    predicted_invalid = 0
    predicted_roles: Counter[str] = Counter()
    truth_roles: Counter[str] = Counter()
    alternative = Counter()
    truth_total = 0
    exact_by_offset: Counter[int] = Counter()
    update_by_offset: Counter[int] = Counter()
    update_total = 0

    for row in rows:
        item = by_id.get(row["item_id"])
        if item is None:
            continue
        matched_items += 1
        truth = _pairs(row, "truth_pairs_private")
        predicted = _pairs(row, "pairs_private")
        if truth == _event_truth(item):
            truth_consistent += 1

        messages = item.get("messages", [])
        history_last = len(messages) - 2
        for target, update in truth:
            truth_total += 1
            if not (0 <= target <= history_last and 0 <= update <= history_last):
                truth_invalid += 1
                truth_roles["out_of_range"] += 1
                continue
            truth_roles[f"{messages[target].get('role')}/{messages[update].get('role')}"] += 1
        for target, update in predicted:
            if not (0 <= target <= history_last and 0 <= update <= history_last):
                predicted_invalid += 1
                predicted_roles["out_of_range"] += 1
                continue
            predicted_roles[f"{messages[target].get('role')}/{messages[update].get('role')}"] += 1

        truth_updates = {update for _target, update in truth}
        update_total += len(truth_updates)
        for offset in range(-3, 4):
            shifted = {(target + offset, update + offset) for target, update in predicted}
            exact_by_offset[offset] += len(truth & shifted)
            update_by_offset[offset] += len(truth_updates & {update + offset for _target, update in predicted})

        user_ordinal = {
            index: ordinal
            for ordinal, index in enumerate(
                index for index, message in enumerate(messages[:-1]) if message.get("role") == "user"
            )
        }
        ordinal_to_user = {value: key for key, value in user_ordinal.items()}
        for label, shift in (
            ("user_ordinal_zero_based", 0),
            ("user_ordinal_one_based", -1),
        ):
            mapped = set()
            for target, update in predicted:
                target_index = ordinal_to_user.get(target + shift)
                update_index = ordinal_to_user.get(update + shift)
                if target_index is not None and update_index is not None:
                    mapped.add((target_index, update_index))
            alternative[label] += len(truth & mapped)

    best_exact_offset = max(exact_by_offset, key=lambda value: (exact_by_offset[value], -abs(value)))
    best_update_offset = max(update_by_offset, key=lambda value: (update_by_offset[value], -abs(value)))
    return {
        "matched_item_ids": matched_items,
        "truth_equals_item_event_positions": truth_consistent,
        "truth_pair_roles": dict(truth_roles),
        "predicted_pair_roles": dict(predicted_roles),
        "truth_invalid_pairs": truth_invalid,
        "predicted_invalid_pairs": predicted_invalid,
        "truth_pairs": truth_total,
        "exact_pair_matches_by_offset": dict(sorted(exact_by_offset.items())),
        "best_exact_offset": best_exact_offset,
        "update_matches_by_offset": dict(sorted(update_by_offset.items())),
        "best_update_offset": best_update_offset,
        "alternative_numbering_matches": dict(alternative),
        "user_ordinal_update_pairs": update_total,
    }


def summarize(items: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    changed = [row for row in rows if _changed(row)]
    by_operation = {}
    for operation in ("revoke", "revise"):
        selected = [row for row in changed if row["operation"] == operation]
        by_operation[operation] = {
            "q2": {
                **_exact_recall(selected, "pairs_private"),
                **_update_recall(selected, "pairs_private"),
            },
            "d1": {
                **_exact_recall(selected, "d1_pairs_private"),
                **_update_recall(selected, "d1_pairs_private"),
            },
        }
    return {
        "rows": len(rows),
        "changed_items": len(changed),
        "definition": {
            "update_only_pair_recall": "true update indices recovered / true unique update indices",
            "update_only_item_recall": "changed items recovering at least one true update index / changed items",
            "exact_pair_recall": "pairs matching both true setting and update indices / true pairs",
        },
        "q2": {
            "all_changed": {
                **_exact_recall(changed, "pairs_private"),
                **_update_recall(changed, "pairs_private"),
            },
            "by_operation": {
                operation: value["q2"] for operation, value in by_operation.items()
            },
            "numbering": _numbering(items, rows),
        },
        "d1": {
            "all_changed": {
                **_exact_recall(changed, "d1_pairs_private"),
                **_update_recall(changed, "d1_pairs_private"),
            },
            "by_operation": {
                operation: value["d1"] for operation, value in by_operation.items()
            },
        },
    }


def run(args: argparse.Namespace) -> int:
    report = summarize(_read_jsonl(args.items), _read_jsonl(args.q2_rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--q2-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
