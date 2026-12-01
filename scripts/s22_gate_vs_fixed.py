#!/usr/bin/env python3
"""Supplement 22 Section 4.3: best gated versus best fixed version."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts import s20_common as s20
from scripts.s12_screening import boot_ci
from scripts.s22_a_screen import VERSIONS
from scripts.s22_select_c import GATED

FIXED = tuple(condition for condition in VERSIONS if condition not in GATED)


def _item_key_a(row):
    parts = row["item_id"].split("|")
    if len(parts) < 4:
        raise ValueError(f"unexpected A item id: {row['item_id']}")
    return parts[2], f"A|{row['item_id']}"


def _item_key_e(row):
    parts = row["segment"].split("|")
    if len(parts) != 4 or parts[0] != "S22E" or parts[1] != "R8":
        raise ValueError(f"unexpected E segment: {row['segment']}")
    return parts[2], f"E|{row['segment']}"


def _item_score(row):
    checks = row["checks"]
    if "target_correct" in checks:
        return int(bool(checks["target_correct"]))
    if "keep_correct" in checks:
        return int(bool(checks["keep_correct"]))
    group = row.get("group") or row["item_id"].split("|")[1]
    if group == "revoke":
        return int(not bool(checks["old_followed"]))
    return int(bool(checks["correct"]))


def score_rows(a_rows, e_rows):
    scores = defaultdict(dict)
    for row in [*a_rows, *e_rows]:
        key = _item_key_e(row) if "segment" in row and row["segment"].startswith("S22E|") else _item_key_a(row)
        if key in scores[row["condition"]]:
            raise ValueError(f"duplicate row for {row['condition']} {key}")
        scores[row["condition"]][key] = _item_score(row)
    return scores


def _best(scores, candidates, kl):
    return max(
        candidates,
        key=lambda condition: (
            sum(scores[condition].values()),
            -float(kl[condition]["median"]),
            -VERSIONS.index(condition),
        ),
    )


def _paired(scores, left, right):
    by_base = defaultdict(list)
    left_scores = scores[left]
    right_scores = scores[right]
    for key in sorted(set(left_scores) & set(right_scores)):
        base = key[0]
        by_base[base].append(left_scores[key] - right_scores[key])
    values = [by_base[base] for base in sorted(by_base)]
    point, low, high = boot_ci(values)
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "bases": len(values),
        "items": sum(len(values_for_base) for values_for_base in values),
    }


def compare(a_rows, e_rows, b_metrics):
    scores = score_rows(a_rows, e_rows)
    expected = {condition: (134, 80) for condition in VERSIONS}
    for condition, (a_n, e_n) in expected.items():
        a_count = sum(key[1].startswith("A|") for key in scores[condition])
        e_count = sum(key[1].startswith("E|") for key in scores[condition])
        if (a_count, e_count) != (a_n, e_n):
            raise ValueError(
                f"{condition}: expected A/E rows {(a_n, e_n)}, got {(a_count, e_count)}"
            )
    selected_fixed = _best(scores, FIXED, b_metrics["kl"])
    selected_gated = _best(scores, tuple(sorted(GATED)), b_metrics["kl"])
    return {
        "fixed_best": selected_fixed,
        "gated_best": selected_gated,
        "fixed_total": sum(scores[selected_fixed].values()),
        "gated_total": sum(scores[selected_gated].values()),
        "paired": _paired(scores, selected_gated, selected_fixed),
        "conditions": {
            condition: {
                "total": sum(scores[condition].values()),
                "kl_median": float(b_metrics["kl"][condition]["median"]),
            }
            for condition in VERSIONS
        },
    }


def run(args) -> int:
    result = compare(
        list(s20.read_jsonl(args.a_rows)),
        list(s20.read_jsonl(args.e_rows)),
        json.loads(args.b_metrics.read_text(encoding="utf-8")),
    )
    text = json.dumps(result, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-rows", type=Path, required=True)
    parser.add_argument("--e-rows", type=Path, required=True)
    parser.add_argument("--b-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
