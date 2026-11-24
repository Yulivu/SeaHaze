#!/usr/bin/env python3
"""P0b Supplement 8, section 3.4: how far is the hold-group patch from crossing the decision line? (CPU only)

Uses margins that were already measured, for hold segments at alpha = 1:

* margin m = S(current) - S(stale); for hold, current is the new rule phrase, so error = (m <= 0);
* d (patch only):          push = d_margin(alpha=1) - none_margin, baseline = no history, no patch;
* b (patch + sessions 3-4): push = b_margin(alpha=1) - c_margin,   baseline = sessions 3-4 without the patch;
* gap to flip = -baseline (only for questions whose baseline is <= 0, i.e. currently wrong);
* enough = push >= gap; wrong direction = push <= 0; otherwise the multiplier needed = gap / push
  (a linear extrapolation in alpha; the observed alpha sweep is printed next to it as a check).

none_margin comes from the B3 CSV (reference_set = demonstration); c_margin from s6_alpha_fixed.csv.
Raw inputs are margins only; every number is recomputed here.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def split(push: np.ndarray, baseline: np.ndarray) -> dict[str, Any]:
    n_all = int(push.size)
    wrong = baseline <= 0
    already_ok = int((~wrong).sum())
    push, baseline = push[wrong], baseline[wrong]
    gap = -baseline
    enough = push >= gap
    reverse = push <= 0
    middle = (~enough) & (~reverse)
    multipliers = gap[middle] / push[middle]
    result: dict[str, Any] = {
        "questions": n_all,
        "baseline_already_correct": already_ok,
        "baseline_wrong_n": int(wrong.sum()),
        "enough_to_cross": f"{int(enough.sum())}/{int(wrong.sum())}",
        "wrong_direction_or_zero": f"{int(reverse.sum())}/{int(wrong.sum())}",
        "right_direction_but_short": f"{int(middle.sum())}/{int(wrong.sum())}",
        "share_enough": float(enough.mean()) if wrong.any() else None,
        "share_wrong_direction": float(reverse.mean()) if wrong.any() else None,
        "gap_median": float(np.median(gap)) if gap.size else None,
        "push_median": float(np.median(push)) if push.size else None,
    }
    if multipliers.size:
        q1, med, q3 = (float(np.quantile(multipliers, q)) for q in (0.25, 0.5, 0.75))
        result["multiplier_needed"] = {
            "n": int(multipliers.size),
            "q1": q1,
            "median": med,
            "q3": q3,
            "min": float(multipliers.min()),
            "max": float(multipliers.max()),
            "share_le_2": float((multipliers <= 2).mean()),
            "share_le_4": float((multipliers <= 4).mean()),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alpha-dir", type=Path, required=True, help="runs/s6/alpha-check-... directory")
    parser.add_argument("--b3-csv", type=Path, required=True, help="stage_b_rules_b3.csv of the B3 recompute")
    parser.add_argument("--reference-set", default="demonstration")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    scores = read_csv(args.alpha_dir / "s6_alpha_scores.csv")
    fixed = {row["question_id"]: row for row in read_csv(args.alpha_dir / "s6_alpha_fixed.csv")}
    none_margin = {
        row["question_id"]: float(row["none_margin"])
        for row in read_csv(args.b3_csv)
        if row["reference_set"] == args.reference_set
    }
    report: dict[str, Any] = {"definition": __doc__, "alpha_dir": str(args.alpha_dir), "groups": {}}
    for variant in ("paraphrase", "original"):
        rows = [
            row
            for row in scores
            if row["arrangement"] == "hold"
            and row["alpha"] == "1"
            and row["trigger_variant"].startswith("paraphrase-") == (variant == "paraphrase")
        ]
        ids = [row["question_id"] for row in rows]
        missing = [value for value in ids if value not in none_margin or value not in fixed]
        if missing:
            raise SystemExit(f"Missing baselines for {missing[:5]}")
        d_push = np.array([float(row["d_margin"]) - none_margin[row["question_id"]] for row in rows])
        d_base = np.array([none_margin[row["question_id"]] for row in rows])
        b_push = np.array([float(row["b_margin"]) - float(fixed[row["question_id"]]["c_margin"]) for row in rows])
        b_base = np.array([float(fixed[row["question_id"]]["c_margin"]) for row in rows])
        observed = {}
        for alpha in sorted({row["alpha"] for row in scores}, key=float):
            sel = [
                row
                for row in scores
                if row["arrangement"] == "hold"
                and row["alpha"] == alpha
                and row["trigger_variant"].startswith("paraphrase-") == (variant == "paraphrase")
            ]
            observed[alpha] = {
                "d_error": f"{sum(float(r['d_margin']) <= 0 for r in sel)}/{len(sel)}",
                "b_error": f"{sum(float(r['b_margin']) <= 0 for r in sel)}/{len(sel)}",
            }
        report["groups"][variant] = {
            "hold_questions": len(rows),
            "hold_segments": len({row["base_question_id"] for row in rows}),
            "d_patch_only_vs_no_history": split(d_push, d_base),
            "b_patch_plus_sessions_3_4_vs_sessions_3_4": split(b_push, b_base),
            "observed_error_by_alpha": observed,
        }
    text = json.dumps(report, indent=2, sort_keys=True)
    output = args.output or args.alpha_dir / "s6_probe_data_only.json"
    output.write_text(text, encoding="utf-8")
    summary = {k: v for k, v in report["groups"].items()}
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
