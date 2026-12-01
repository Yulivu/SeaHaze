#!/usr/bin/env python3
"""Supplement 24 Section 7: frozen K1/K2 decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def judge(combine, r8):
    a = combine["a_table"]
    table = r8["table"]

    d16_revise = int(a["D16"]["revise_correct"]["k"])
    b1_revise = int(a["b1"]["revise_correct"]["k"])
    explicit_revise = int(a["explicit"]["revise_correct"]["k"])
    route_revise = int(a["route"]["revise_correct"]["k"])
    d16_revoke_old = int(a["D16"]["revoke_old_followed"]["k"])

    k1 = {
        "d16_revise": d16_revise,
        "b1_revise": b1_revise,
        "revise_gain_over_b1": d16_revise - b1_revise,
        "gain_at_least_5": d16_revise >= b1_revise + 5,
        "explicit_revise": explicit_revise,
        "route_revise": route_revise,
        "at_least_higher_baseline": d16_revise >= max(explicit_revise, route_revise),
        "revoke_old_followed": d16_revoke_old,
        "revoke_at_most_4": d16_revoke_old <= 4,
    }
    k1["pass"] = all(
        k1[key]
        for key in ("gain_at_least_5", "at_least_higher_baseline", "revoke_at_most_4")
    )

    d16 = table["D16"]
    b1 = table["b1"]
    k2 = {
        "d16_total": int(d16["total_correct"]),
        "b1_total": int(b1["total_correct"]),
        "total_not_below_b1_minus_2": int(d16["total_correct"]) >= int(b1["total_correct"]) - 2,
        "d16_keep": int(d16["keep_correct"]),
        "b1_keep": int(b1["keep_correct"]),
        "keep_not_below_b1_minus_2": int(d16["keep_correct"]) >= int(b1["keep_correct"]) - 2,
    }
    k2["pass"] = k2["total_not_below_b1_minus_2"] and k2["keep_not_below_b1_minus_2"]

    b1_target = int(b1["target_revise_correct"]) + int(b1["target_revoke_correct"])
    upper = table["upper"]
    upper_target = int(upper["target_revise_correct"]) + int(upper["target_revoke_correct"])
    upper_difference = {
        "upper_target_correct": upper_target,
        "upper_target_n": int(upper["target_revise_n"]) + int(upper["target_revoke_n"]),
        "b1_target_correct": b1_target,
        "b1_target_n": int(b1["target_revise_n"]) + int(b1["target_revoke_n"]),
        "difference": upper_target - b1_target,
    }
    return {
        "phase": "S24_K1_K2",
        "K1": k1,
        "K2": k2,
        "upper_target": upper_difference,
        "worth_new_dev": k1["pass"] and k2["pass"],
        "conclusion": (
            "值得在新开发题上做"
            if k1["pass"] and k2["pass"]
            else "停止这个方向，继续用 b1"
        ),
    }


def run(combine_path: Path, r8_path: Path, out_path: Path | None) -> int:
    report = judge(
        json.loads(combine_path.read_text(encoding="utf-8")),
        json.loads(r8_path.read_text(encoding="utf-8")),
    )
    text = json.dumps(report, indent=2) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--combine", type=Path, required=True)
    parser.add_argument("--r8", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    return run(args.combine, args.r8, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
