#!/usr/bin/env python3
"""Compute the frozen S24 dependence threshold and summary."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from scripts import s20_common as s20
from scripts.s24_replay import pick_theta


def _rows(path):
    return s20.read_jsonl(path)


def _quantiles(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {"n": 0, "median": None, "p10": None, "p90": None}
    p10 = ordered[max(0, math.ceil(0.1 * len(ordered)) - 1)]
    p90 = ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)]
    return {
        "n": len(ordered),
        "median": statistics.median(ordered),
        "p10": p10,
        "p90": p90,
    }


def run(args) -> int:
    a = _rows(args.a)
    b = _rows(args.b)
    f_target = _rows(args.f_target)
    f_keep = _rows(args.f_keep)
    if len(a) != 134 or len(b) != 134 or len(f_target) != 134 or len(f_keep) != 67:
        raise ValueError(
            f"unexpected D row counts: {len(a)}, {len(b)}, "
            f"{len(f_target)}, {len(f_keep)}"
        )
    calories = [row["max_d"] for row in b] + [row["max_d"] for row in f_keep]
    theta = pick_theta(calories, max_fire=10)
    classes = {
        "a": {
            "n": len(a),
            "max_d": _quantiles([row["max_d"] for row in a]),
            "fire": sum(float(row["max_d"]) > theta for row in a),
            "revoke_fire": sum(
                float(row["max_d"]) > theta
                for row in a
                if row["group"] == "revoke"
            ),
            "revise_fire": sum(
                float(row["max_d"]) > theta
                for row in a
                if row["group"] == "revise"
            ),
        },
        "b": {
            "n": len(b),
            "max_d": _quantiles([row["max_d"] for row in b]),
            "fire": sum(float(row["max_d"]) > theta for row in b),
        },
        "f_target": {
            "n": len(f_target),
            "max_d": _quantiles([row["max_d"] for row in f_target]),
            "target_rule_d": _quantiles([row["d_values"][0] for row in f_target]),
            "fire": sum(float(row["max_d"]) > theta for row in f_target),
            "target_winner": sum(
                row["winner"] is not None and int(row["winner"]) == 0
                for row in f_target
            ),
            "target_winner_fire": sum(
                row["winner"] is not None
                and int(row["winner"]) == 0
                and float(row["max_d"]) > theta
                for row in f_target
            ),
        },
        "f_keep": {
            "n": len(f_keep),
            "max_d": _quantiles([row["max_d"] for row in f_keep]),
            "fire": sum(float(row["max_d"]) > theta for row in f_keep),
        },
    }
    report = {
        "phase": "S24_theta",
        "theta": theta,
        "max_fire": 10,
        "theta_source_n": len(calories),
        "classes": classes,
        "metadata": {
            "code_commit": s20.code_commit(),
            "d_rows": {
                "a": str(args.a),
                "b": str(args.b),
                "f_target": str(args.f_target),
                "f_keep": str(args.f_keep),
            },
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"theta": theta, "classes": classes}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--f-target", type=Path, required=True)
    parser.add_argument("--f-keep", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
