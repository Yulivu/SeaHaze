#!/usr/bin/env python3
"""Determine the conditional Q7 type-by-setting grid from C1 diagnostics."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _type_summary(cells: dict[str, dict]) -> dict[str, dict[str, float | int]]:
    totals = defaultdict(lambda: {"n": 0, "correct": 0.0, "invalid": 0.0})
    for key, value in cells.items():
        reset_type, _operation, _ambiguity = key.split("|")
        count = int(value["n"])
        totals[reset_type]["n"] += count
        totals[reset_type]["correct"] += float(value["gated_score"]) * count
        totals[reset_type]["invalid"] += float(value["invalid_rate"]) * count
    return {
        reset_type: {
            "n": value["n"],
            "gated_score": value["correct"] / value["n"] if value["n"] else None,
            "invalid_rate": value["invalid"] / value["n"] if value["n"] else None,
        }
        for reset_type, value in sorted(totals.items())
    }


def plan(diagnostics: dict) -> dict:
    conditions = diagnostics["s6b"]["conditions"]
    none = _type_summary(conditions["none"]["cells"])
    v4_given = _type_summary(conditions["v4-given"]["cells"])
    measurable = {
        reset_type
        for reset_type, value in diagnostics["s5"]["measurable_types"].items()
        if value["measurable"]
    }
    output = {}
    for reset_type in sorted(none):
        base = none[reset_type]
        treated = v4_given.get(reset_type, {"n": 0, "gated_score": None, "invalid_rate": None})
        gain = (
            float(treated["gated_score"]) - float(base["gated_score"])
            if treated["gated_score"] is not None and base["gated_score"] is not None
            else None
        )
        no_gain_grid = bool(
            reset_type in measurable
            and base["n"] >= 15
            and gain is not None
            and gain < 0.10
        )
        degeneration_grid = bool(
            treated["invalid_rate"] is not None
            and float(treated["invalid_rate"]) > 0.10
        )
        output[reset_type] = {
            "n": base["n"],
            "measurable_type": reset_type in measurable,
            "none_score": base["gated_score"],
            "v4_given_score": treated["gated_score"],
            "v4_given_gain": gain,
            "v4_given_invalid_rate": treated["invalid_rate"],
            "no_gain_grid": no_gain_grid,
            "degeneration_grid": degeneration_grid,
            "grids": (
                ["e4-g32", "e6-g16", "e6-g32", "e8-g32"]
                if no_gain_grid
                else []
            )
            + (["e4-g4", "e4-g8"] if degeneration_grid else []),
        }
    triggered = any(value["grids"] for value in output.values())
    return {
        "triggered": triggered,
        "measurable_types": sorted(measurable),
        "types": output,
        "status": "RUN_CONDITIONAL_GRIDS" if triggered else "NOT_TRIGGERED",
    }


def run(args: argparse.Namespace) -> int:
    report = plan(json.loads(args.diagnostics.read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
