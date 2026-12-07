#!/usr/bin/env python3
"""Aggregate cross-family ReSet judge votes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.reset.judges import majority_label, vote_decision
from seahaze.reset.metrics import fleiss_kappa, pairwise_agreement
from seahaze.reset.types import Operation


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_model(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("judge must be NAME=ROW_DIR")
    return name, Path(path)


def run(args) -> int:
    items = {str(item["item_id"]): item for item in _read_jsonl(args.items)}
    judges = {}
    summaries = {}
    for name, row_dir in args.judge:
        rows = _read_jsonl(row_dir / "judge_rows_private.jsonl")
        judges[name] = {str(row["item_id"]): int(row["label"] == "yes") for row in rows}
        summaries[name] = {
            "items": len(rows),
            "yes": sum(row["label"] == "yes" for row in rows),
            "no": sum(row["label"] == "no" for row in rows),
        }
    common = sorted(set.intersection(*(set(values) for values in judges.values())))
    ratings = [[judges[name][item_id] for name in sorted(judges)] for item_id in common]
    decisions = []
    for item_id in common:
        item = items[item_id]
        operation = Operation(item["operation"])
        labels = [judges[name][item_id] == 1 for name in sorted(judges)]
        decision = vote_decision(operation, labels)
        decisions.append(
            {
                "item_id": item_id,
                "reset_type": item["reset_type"],
                "operation": item["operation"],
                "decision": decision,
                "majority": majority_label(["yes" if label else "no" for label in labels]),
            }
        )
    by_operation = {}
    for operation in sorted({row["operation"] for row in decisions}):
        selected = [row for row in decisions if row["operation"] == operation]
        by_operation[operation] = {
            "n": len(selected),
            "accepted": sum(row["decision"]["accepted"] for row in selected),
            "disputed": sum(row["decision"]["disputed"] for row in selected),
            "yes_votes": sum(row["decision"]["yes"] for row in selected),
            "no_votes": sum(row["decision"]["no"] for row in selected),
            "majority_yes": sum(row["majority"] == "yes" for row in selected),
            "majority_no": sum(row["majority"] == "no" for row in selected),
            "majority_tie": sum(row["majority"] is None for row in selected),
        }
    report = {
        "judges": summaries,
        "common_items": len(common),
        "pairwise_agreement": pairwise_agreement(judges),
        "fleiss_kappa_yes_no": fleiss_kappa(ratings),
        "by_operation": by_operation,
        "all_accepted": sum(row["decision"]["accepted"] for row in decisions),
        "all_disputed": sum(row["decision"]["disputed"] for row in decisions),
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "s4_judge_aggregate.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--judge", action="append", type=_parse_model, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
