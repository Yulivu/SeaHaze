#!/usr/bin/env python3
"""Replace T3/T4/T6 base-rate cells with original-history measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(args: argparse.Namespace) -> int:
    original = json.loads(args.original.read_text(encoding="utf-8"))
    raw = json.loads(args.raw_history.read_text(encoding="utf-8"))
    cells = dict(original["cells"])
    overrides = []
    for cell, value in raw["cells"].items():
        cells[cell] = value
        overrides.append(
            {
                "cell": cell,
                "n": value["n"],
                "old_behavior_rate": value["old_behavior_rate"],
                "retained": value["retained"],
            }
        )
    report = {
        **original,
        "cells": dict(sorted(cells.items())),
        "raw_history_overrides": sorted(overrides, key=lambda row: row["cell"]),
        "raw_history_source": raw["history_source"],
        "raw_history_jobs": raw["jobs"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(cells), "overrides": len(overrides)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--raw-history", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
