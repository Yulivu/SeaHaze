#!/usr/bin/env python3
"""Count focus revision value statuses, without emitting private content."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create, validate_items
from seahaze.reset.design import p7_design_valid
from seahaze.reset.revision_values import revision_value_status


def summarize(items):
    validate_items(items)
    counts = Counter()
    for item in items:
        if item.get("operation") != "revise":
            continue
        kind = item["reset_type"]
        status = revision_value_status(item)
        counts[(kind, "total")] += 1
        counts[(kind, status)] += 1
        if p7_design_valid(item):
            counts[(kind, f"design_valid_{status}")] += 1
    return {
        "items": len(items),
        "design_valid_items": sum(p7_design_valid(item) for item in items),
        "revision_by_type": {
            kind: {key: count for (k, key), count in sorted(counts.items()) if k == kind}
            for kind in sorted({kind for kind, _ in counts})
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.items.open(encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle if line.strip()]
    result = summarize(items)
    _private_create(args.out, result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
