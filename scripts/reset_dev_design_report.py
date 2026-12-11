#!/usr/bin/env python3
"""Recompute the historical dev main table from saved scores on the P7 matrix."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _metric, _score
from scripts.reset_p4_report import CONDITIONS, SUBSETS
from scripts.reset_p11_a_dev import _private_create, validate_items
from seahaze.reset.checks import norm
from seahaze.reset.design import p7_design_valid
from seahaze.reset.revision_values import revision_value_status


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def recover_scores(items, responses, stored, clues):
    by_id = {str(item["item_id"]): item for item in items}
    saved = {(str(row["item_id"]), row["condition"]): row for row in stored}
    if len(saved) != len(stored):
        raise ValueError("duplicate saved scores")
    output, seen = [], set()
    for response in responses:
        key = (str(response["item_id"]), response["condition"])
        if key in seen or key not in saved or key[0] not in by_id:
            raise ValueError("saved response and score coverage mismatch")
        seen.add(key)
        row = _score(by_id[key[0]], response, clues)
        if any(row[field] != saved[key][field] for field in ("valid", "raw_correct", "gated_correct")):
            raise ValueError("recomputed score disagrees with saved score")
        output.append(row)
    if seen != set(saved):
        raise ValueError("saved response and score coverage mismatch")
    return output


def report(items, rows):
    validate_items(items)
    by_id = {str(item["item_id"]): item for item in items}
    keyed = {}
    for row in rows:
        key = (str(row["item_id"]), row["condition"])
        if key in keyed or key[0] not in by_id or key[1] not in CONDITIONS:
            raise ValueError("unknown or duplicate saved main-table row")
        item = by_id[key[0]]
        if any(row.get(field) != item.get(field) for field in ("base_id", "reset_type", "operation")):
            raise ValueError("saved scores do not match item metadata")
        keyed[key] = row
    if len(keyed) != len(items) * len(CONDITIONS):
        raise ValueError("incomplete saved main-table coverage")
    excluded = Counter(f'{item["reset_type"]}|{item["operation"]}'
                       for item in items if not p7_design_valid(item))
    bad_prefix_ids = set()
    for item in items:
        if item["reset_type"] == "T3" and item["operation"] == "revise":
            old = norm(str(item["setting"].get("old_value") or ""))
            new = norm(str(item["setting"].get("new_value") or ""))
            if not old or not new or old.startswith(new) or new.startswith(old):
                bad_prefix_ids.add(str(item["item_id"]))
    revision_status = Counter(revision_value_status(item) for item in items if p7_design_valid(item))
    output = {"total_items": len(items), "design_valid_items": sum(p7_design_valid(item) for item in items),
              "design_excluded_counts": dict(sorted(excluded.items())),
              "malformed_prefix_revision_items": len(bad_prefix_ids),
              "design_valid_revision_status": dict(sorted(revision_status.items())), "tables": {}}
    for name, include in (("design_valid", lambda item: p7_design_valid(item)),
                          ("design_valid_without_malformed_prefix", lambda item: p7_design_valid(item)
                           and str(item["item_id"]) not in bad_prefix_ids),
                          ("design_valid_without_same_or_unknown_revision", lambda item: p7_design_valid(item)
                           and revision_value_status(item) in {"not_applicable", "different"})):
        kept = [row for (item_id, _), row in keyed.items() if include(by_id[item_id])]
        tables = {}
        for subset, predicate in SUBSETS.items():
            tables[subset] = {}
            for condition in CONDITIONS:
                selected = [row for row in kept if row["condition"] == condition and predicate(row)]
                metrics = _metric(selected)
                if metrics:
                    changed = [row for row in selected if row["operation"] in {"revoke", "revise"}]
                    keep = [row for row in selected if row["operation"] == "keep"]
                    metrics["counts"] = {
                        "target_correct": sum(row["gated_correct"] for row in selected), "target_n": len(selected),
                        "changed_correct": sum(row["gated_correct"] for row in changed), "changed_n": len(changed),
                        "keep_correct": sum(row["gated_correct"] for row in keep), "keep_n": len(keep),
                    }
                tables[subset][condition] = metrics
        output["tables"][name] = tables
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--scored", type=Path, action="append", required=True)
    parser.add_argument("--responses", type=Path, action="append", required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    items = read_rows(args.items)
    responses = [row for path in args.responses for row in read_rows(path)]
    stored = [row for path in args.scored for row in read_rows(path)]
    clues = _clue_phrases(json.loads(args.phrase_table.read_text(encoding="utf-8")))
    result = report(items, recover_scores(items, responses, stored, clues))
    _private_create(args.out, result)
    print(json.dumps({key: value for key, value in result.items() if key != "tables"}), flush=True)


if __name__ == "__main__":
    main()
