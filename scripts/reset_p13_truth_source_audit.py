#!/usr/bin/env python3
"""Audit additional recorded dev-event labels without assuming missing truth."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_p7_eight_main import select_items
from scripts.reset_p11_a_dev import _private_create
from scripts.reset_p13_detector_engine import prepare_histories
from seahaze.reset.p13_detector_truth import build_history_truth, coverage_counts
from seahaze.reset.p13_truth_source import recorded_source_items


def audit(original, v1, v2, *, expected_total=395):
    selected = select_items(v2, expected_total)
    histories, mapping = prepare_histories(selected)
    baseline = coverage_counts(build_history_truth(selected, histories, mapping, source_items=v2))
    combined, replay = recorded_source_items(original, v1, v2)
    recovered = coverage_counts(build_history_truth(selected, histories, mapping, source_items=combined))
    if (baseline["histories"] != recovered["histories"] or baseline["events"] != recovered["events"]
            or recovered["unknown"] > baseline["unknown"]):
        raise ValueError("recorded truth audit altered the selected event universe")
    return {"replay": replay, "baseline": baseline, "recovered": recovered,
            "truth_complete": recovered["unknown"] == 0}


def main():
    parser = argparse.ArgumentParser()
    for name in ("original", "v1", "v2", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--expected-total", type=int, default=395)
    args = parser.parse_args()
    raw = [path.read_bytes() for path in (args.original, args.v1, args.v2)]
    inputs = [[json.loads(line) for line in value.splitlines() if line.strip()] for value in raw]
    summary = audit(*inputs, expected_total=args.expected_total)
    _private_create(args.out, {"stage": "p13_recorded_truth_audit", "code_commit": args.code_commit,
                               "input_digests_private": [hashlib.sha256(value).hexdigest() for value in raw],
                               **summary})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
