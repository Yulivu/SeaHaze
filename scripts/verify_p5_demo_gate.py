#!/usr/bin/env python3
"""Verify a rebuilt P5 demo aggregate against the delivered aggregate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _score(table: dict, condition: str) -> float | None:
    return (
        table.get(condition, {})
        .get("overall", {})
        .get("gated_score")
    )


def run(args: argparse.Namespace) -> int:
    actual = json.loads(args.actual.read_text(encoding="utf-8"))
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    checks = []
    if int(actual["demo_items"]) != int(expected["demo_items"]):
        checks.append(
            {
                "source": "demo_items",
                "condition": None,
                "actual": actual["demo_items"],
                "expected": expected["demo_items"],
                "match": False,
            }
        )
    sources = ["api", *sorted(actual.get("open_models", {}))]
    for source in sources:
        actual_table = actual["api"] if source == "api" else actual["open_models"].get(source, {})
        expected_table = (
            expected["api"]
            if source == "api"
            else expected["open_models"].get(source, {})
        )
        for condition in ("none", "latest"):
            actual_value = _score(actual_table, condition)
            expected_value = _score(expected_table, condition)
            matches = (
                actual_value is not None
                and expected_value is not None
                and abs(actual_value - expected_value) <= 1e-12
            )
            checks.append(
                {
                    "source": source,
                    "condition": condition,
                    "actual": actual_value,
                    "expected": expected_value,
                    "match": matches,
                }
            )
    passed = all(check["match"] for check in checks)
    result = {
        "checks": len(checks),
        "passed": sum(bool(check["match"]) for check in checks),
        "all_match": passed,
        "values": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checks": result["checks"], "passed": result["passed"]}, indent=2))
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
