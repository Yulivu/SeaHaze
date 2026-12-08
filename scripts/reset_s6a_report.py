#!/usr/bin/env python3
"""Summarize S6a and apply the frozen escalation decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.reset.gates import s6a_decision


def run(args) -> int:
    scores = json.loads(args.score_metrics.read_text(encoding="utf-8"))
    detection = json.loads(args.detection_metrics.read_text(encoding="utf-8"))
    overall = {}
    by_type = {}
    for condition in ("none", "v4-auto", "v4-given"):
        overall[condition] = scores[condition]["overall"][condition]
        by_type[condition] = scores[condition]["by_type"]
    decision = s6a_decision(
        overall["none"]["gated_score"],
        overall["v4-auto"]["gated_score"],
        overall["v4-given"]["gated_score"],
    )
    by_type_gain = {}
    for reset_type in sorted(by_type["none"]):
        by_type_gain[reset_type] = {
            "none": by_type["none"][reset_type]["gated_score"],
            "v4-auto": by_type["v4-auto"][reset_type]["gated_score"],
            "v4-given": by_type["v4-given"][reset_type]["gated_score"],
        }
    report = {
        "overall": overall,
        "by_type": by_type_gain,
        "detection": detection["metrics"],
        "decision": decision,
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "s6a_decision.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-metrics", type=Path, required=True)
    parser.add_argument("--detection-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
