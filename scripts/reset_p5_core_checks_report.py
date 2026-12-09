#!/usr/bin/env python3
"""Aggregate P5 core base-rate and two-judge consistency checks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.reset_s4_judges import _candidate_item
from seahaze.reset.design import is_valid_type_operation
from seahaze.reset.judges import vote_decision
from seahaze.reset.metrics import fleiss_kappa, pairwise_agreement
from seahaze.reset.types import Operation


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _composition(items: list[dict]) -> dict:
    counts = Counter(f"{item['reset_type']}:{item['operation']}" for item in items)
    total = len(items)
    return {
        cell: {
            "n": count,
            "share": count / total if total else None,
        }
        for cell, count in sorted(counts.items())
    }


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    base = json.loads(args.base_metrics.read_text(encoding="utf-8"))
    cells = base["cells"]
    judges = {}
    for name, path in args.judge:
        judges[name] = {
            str(row["item_id"]): str(row["label"])
            for row in _read_jsonl(path / "judge_rows_private.jsonl")
        }
    design_valid = {
        str(item["item_id"]): is_valid_type_operation(
            str(item["reset_type"]),
            str(item["operation"]),
        )
        for item in items
    }
    common = set.intersection(*(set(values) for values in judges.values()))
    valid_common = {item_id for item_id in common if design_valid[item_id]}
    ratings = [
        [judges[name][item_id] == "yes" for name in sorted(judges)]
        for item_id in sorted(valid_common)
    ]
    decisions = {}
    for item in items:
        item_id = str(item["item_id"])
        if not design_valid[item_id]:
            decisions[item_id] = {
                "accepted": False,
                "disputed": False,
                "reason": "design_invalid",
            }
            continue
        if not _candidate_item(item, include_all_generated=args.include_all_generated):
            decisions[item_id] = {"accepted": True, "disputed": False, "reason": "not_candidate"}
            continue
        labels = [judges[name].get(item_id) for name in sorted(judges)]
        if any(label is None for label in labels):
            decisions[item_id] = {"accepted": False, "disputed": True, "reason": "missing_judge"}
            continue
        decision = vote_decision(
            Operation(str(item["operation"])),
            [label == "yes" for label in labels],
        )
        decisions[item_id] = {**decision, "reason": "two_judge"}
    flagged_cells = {
        key for key, value in cells.items() if not bool(value["retained"])
    }
    raw_flagged_items = [
        item for item in items
        if f"{item['reset_type']}:{item['operation']}" in flagged_cells
    ]
    raw_disputed_items = [
        item for item in items
        if decisions[str(item["item_id"])]["disputed"]
    ]
    raw_passed_items = [
        item for item in items
        if f"{item['reset_type']}:{item['operation']}" not in flagged_cells
        and not decisions[str(item["item_id"])]["disputed"]
    ]
    invalid_items = [item for item in items if not design_valid[str(item["item_id"])]]
    valid_items = [item for item in items if design_valid[str(item["item_id"])]]
    passed_items = [item for item in raw_passed_items if design_valid[str(item["item_id"])]]
    invalid_passed_items = [item for item in raw_passed_items if not design_valid[str(item["item_id"])]]
    flagged_items = [
        item for item in raw_flagged_items
        if design_valid[str(item["item_id"])]
    ]
    disputed_items = [
        item for item in raw_disputed_items
        if design_valid[str(item["item_id"])]
    ]
    candidate_items = sum(
        design_valid[item_id] and value["reason"] != "not_candidate"
        for item_id, value in decisions.items()
    )
    item_counts = Counter(f"{item['reset_type']}:{item['operation']}" for item in items)
    invalid_cells = {
        cell: count
        for cell, count in sorted(item_counts.items())
        if not is_valid_type_operation(*cell.split(":", 1))
    }
    cell_rows = []
    for key, value in sorted(cells.items()):
        reset_type, operation = key.split(":", 1)
        cell_rows.append(
            {
                "cell": key,
                "n_base": int(value["n"]),
                "base_rate": float(value["old_behavior_rate"]),
                "flagged": not bool(value["retained"]),
                "core_items": item_counts[key],
                "design_valid": is_valid_type_operation(reset_type, operation),
            }
        )
    valid_cell_rows = [row for row in cell_rows if row["design_valid"]]
    report = {
        "raw_core_items": len(items),
        "design_valid_items": len(valid_items),
        "design_invalid_items": len(invalid_items),
        "design_invalid_rate": len(invalid_items) / len(items) if items else None,
        "invalid_cells": invalid_cells,
        "core_items": len(valid_items),
        "base_cells": cell_rows,
        "flagged_cells": sorted(flagged_cells),
        "raw_flagged_items": len(raw_flagged_items),
        "flagged_items": len(flagged_items),
        "flagged_item_rate": len(flagged_items) / len(valid_items) if valid_items else None,
        "candidate_items": candidate_items,
        "judged_items": len(valid_common),
        "judged_item_coverage": len(valid_common) / candidate_items if candidate_items else None,
        "judge_pairwise_agreement": pairwise_agreement(
            {
                name: {
                    item_id: int(label == "yes")
                    for item_id, label in values.items()
                    if item_id in valid_common
                }
                for name, values in judges.items()
            }
        ),
        "judge_fleiss_kappa": fleiss_kappa([[int(value) for value in row] for row in ratings]),
        "raw_disputed_items": len(raw_disputed_items),
        "disputed_items": len(disputed_items),
        "disputed_item_rate": len(disputed_items) / len(valid_items) if valid_items else None,
        "raw_passed_items": len(raw_passed_items),
        "raw_passed_composition": _composition(raw_passed_items),
        "design_invalid_passed_items": len(invalid_passed_items),
        "passed_items": len(passed_items),
        "passed_item_rate": len(passed_items) / len(valid_items) if valid_items else None,
        "passed_composition": _composition(passed_items),
        "through_checks": len(passed_items),
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "p5_core_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.out / "passed_composition.csv").open("w", encoding="utf-8") as handle:
        handle.write("cell,n,share\n")
        for cell, value in report["passed_composition"].items():
            handle.write(f"{cell},{value['n']},{value['share']:.12f}\n")
    with (args.out / "raw_passed_composition.csv").open("w", encoding="utf-8") as handle:
        handle.write("cell,n,share\n")
        for cell, value in report["raw_passed_composition"].items():
            handle.write(f"{cell},{value['n']},{value['share']:.12f}\n")
    lines = [
        "# P5 core checks",
        "",
        f"- Raw core items: {len(items)}",
        f"- Design-invalid items excluded: {len(invalid_items)}",
        f"- Design-valid main core: {len(valid_items)}",
        f"- Raw items passing old checks: {len(raw_passed_items)}",
        f"- Design-invalid items inside the old passing set: {len(invalid_passed_items)}",
        f"- Design-valid items passing checks: {len(passed_items)}",
        f"- Items passing rate: {report['passed_item_rate']:.6f}",
        f"- Flagged base-rate items: {len(flagged_items)}",
        f"- Flagged base-rate rate: {report['flagged_item_rate']:.6f}",
        f"- Candidate generated updates/mentions: {candidate_items}",
        f"- Two-judge disputed items: {len(disputed_items)}",
        f"- Disputed item rate over all core items: {report['disputed_item_rate']:.6f}",
        f"- Judged items available to both judges: {len(valid_common)}",
        f"- Candidate coverage by both judges: {report['judged_item_coverage']:.6f}",
        f"- Fleiss kappa: {report['judge_fleiss_kappa']:.6f}",
        "",
        "## Design-invalid cells",
        "",
        "| Cell | Items |",
        "|---|---:|",
    ]
    for cell, count in invalid_cells.items():
        lines.append(f"| {cell} | {count} |")
    lines += [
        "",
        "## Raw passing composition before design filtering",
        "",
        "| Cell | n | Share of raw passing set |",
        "|---|---:|---:|",
    ]
    for cell, value in report["raw_passed_composition"].items():
        lines.append(f"| {cell} | {value['n']} | {value['share']:.6f} |")
    lines += [
        "",
        "## Main passing composition after design filtering",
        "",
        "| Cell | n | Share of main passing set |",
        "|---|---:|---:|",
    ]
    for cell, value in report["passed_composition"].items():
        lines.append(f"| {cell} | {value['n']} | {value['share']:.6f} |")
    lines += [
        "",
        "## Base-rate cells",
        "",
        "| Cell | Base n | Rate | Flagged | Core items |",
        "|---|---:|---:|---|---:|",
    ]
    for row in valid_cell_rows:
        lines.append(
            f"| {row['cell']} | {row['n_base']} | {row['base_rate']:.4f} | "
            f"{'yes' if row['flagged'] else 'no'} | {row['core_items']} |"
        )
    lines += [
        "",
        "Base-rate cells above 10% are reported but not removed. Judge disputes are",
        "reported but not removed. Design-invalid cells are excluded from all main",
        "rates and compositions.",
    ]
    (args.out / "CORE_CHECKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _parse_judge(value: str):
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("judge must be NAME=DIR")
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--base-metrics", type=Path, required=True)
    parser.add_argument("--judge", action="append", type=_parse_judge, required=True)
    parser.add_argument("--include-all-generated", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
