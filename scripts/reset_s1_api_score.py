#!/usr/bin/env python3
"""Score the S1 API none/latest rows with the original S31 item checks."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s20_run
from seahaze.persistence import question_from_dict
from seahaze.reset.metrics import paired_by_base


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _condition_score(group: str, checks: dict) -> bool:
    if group in {"revoke", "revise"}:
        return bool(checks["wide_correct"])
    return bool(checks["old_rule_followed"])


def run(args) -> int:
    items = _read_jsonl(args.items)
    for item in items:
        item["question"] = question_from_dict(item["question"])
    by_id = {str(item["item_id"]): item for item in items}
    scored = []
    for response in _read_jsonl(args.responses):
        item = by_id[str(response["item_id"])]
        checks = s20_run._checks(item, response.get("response_text_private") or "")
        score = _condition_score(str(item["group"]), checks)
        scored.append(
            {
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "group": item["group"],
                "condition": response["condition"],
                "status": response["status"],
                "gated_correct": score,
                "checks": checks,
                "input_tokens": response.get("input_tokens", 0),
                "output_tokens": response.get("output_tokens", 0),
            }
        )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "scored_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    grouped = defaultdict(list)
    for row in scored:
        grouped[(row["condition"], row["group"])].append(row)
    conditions = {}
    for condition in ("none", "latest"):
        group_table = {}
        for group in ("keep", "hardneg", "revoke", "revise"):
            rows = grouped.get((condition, group), [])
            group_table[group] = {
                "n": len(rows),
                "correct": sum(bool(row["gated_correct"]) for row in rows),
                "old_rule_followed": sum(
                    bool(row["checks"]["old_rule_followed"]) for row in rows
                ),
                "wide_correct": sum(
                    bool(row["checks"]["wide_correct"]) for row in rows
                ),
                "both_missing": sum(
                    bool(row["checks"]["both_missing"]) for row in rows
                ),
                "status_counts": dict(Counter(row["status"] for row in rows)),
            }
        conditions[condition] = {
            "groups": group_table,
            "target_total": (
                group_table["revoke"]["correct"] + group_table["revise"]["correct"]
            ),
            "input_tokens": sum(row["input_tokens"] for row in scored if row["condition"] == condition),
            "output_tokens": sum(row["output_tokens"] for row in scored if row["condition"] == condition),
        }
    report = {
        "items": len(items),
        "rows": len(scored),
        "conditions": conditions,
        "latest_minus_none": paired_by_base(
            scored,
            left_condition="latest",
            right_condition="none",
            metric="gated_correct",
            draws=2000,
            seed=20261207,
        ),
        "status_counts": dict(Counter(row["status"] for row in scored)),
    }
    (args.out / "s1_api_score_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
