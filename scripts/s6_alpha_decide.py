#!/usr/bin/env python3
"""P0b Supplement 6, section 2.5: pure-CPU decision over the alpha-check CSVs.

Reads the CSVs written by s6_alpha_check.py (raw margins and log-prob sums only), recomputes every
rate from them, and picks the smallest alpha for which

* the b error rate (patch + sessions 3-4 in context, paraphrase triggers) is <= 0.20 for hold,
  modify AND withdraw, and
* |side effect| (mean nat/token on generic Alpaca text, averaged over the patches) is <= 0.02.

Error = margin <= 0 with margin = S(current) - S(stale). Rates are k/n over (segment x trigger) pairs.
Intervals: 1000 bootstrap resamples, seed 20261122, resampling unit = base segment (its 3 paraphrase
triggers are drawn together), 2.5% and 97.5% quantiles. Only numpy and the standard library are used.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261122
RESAMPLES = 1000
ERROR_LIMIT = 0.20
SIDE_LIMIT = 0.02
ARRANGEMENTS = ("hold", "modify", "withdraw")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dedupe(rows: list[dict[str, str]], key_fields: tuple[str, ...]) -> list[dict[str, str]]:
    """Keep the last row per key (a resumed run may re-append a row after a crash)."""
    latest: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        latest[tuple(row[field] for field in key_fields)] = row
    return list(latest.values())


def ratio_with_interval(numerators: list[float], denominators: list[float]) -> dict[str, Any]:
    """Ratio of sums over base segments, with a segment-level percentile bootstrap."""
    num = np.asarray(numerators, dtype=float)
    den = np.asarray(denominators, dtype=float)
    count = int(num.size)
    if count == 0 or float(den.sum()) == 0.0:
        return {"segments": count, "value": None, "low": None, "high": None}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, count, size=(RESAMPLES, count))
    totals = den[draws].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = num[draws].sum(axis=1) / totals
    ratios = ratios[np.isfinite(ratios)]
    return {
        "segments": count,
        "value": float(num.sum() / den.sum()),
        "low": float(np.quantile(ratios, 0.025)) if ratios.size else None,
        "high": float(np.quantile(ratios, 0.975)) if ratios.size else None,
    }


def error_rate(per_segment: dict[str, list[bool]]) -> dict[str, Any]:
    ids = sorted(per_segment)
    errors = [float(sum(per_segment[i])) for i in ids]
    totals = [float(len(per_segment[i])) for i in ids]
    result = ratio_with_interval(errors, totals)
    result["k"] = int(sum(errors))
    result["n"] = int(sum(totals))
    result["text"] = f"{result['k']}/{result['n']}"
    return result


def margin_errors(
    rows: list[dict[str, str]],
    column: str,
    *,
    arrangement: str | None,
    variant: str,
) -> dict[str, list[bool]]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        if arrangement is not None and row["arrangement"] != arrangement:
            continue
        is_paraphrase = row["trigger_variant"].startswith("paraphrase-")
        if (variant == "paraphrase") != is_paraphrase:
            continue
        grouped[row["base_question_id"]].append(float(row[column]) <= 0.0)
    return grouped


def recall_ratio(
    recall_rows: list[dict[str, str]],
    fixed_rows: list[dict[str, str]],
    column: str,
    arrangements: tuple[str, ...],
) -> dict[str, Any]:
    """Rec = sum(l_method - l_window) / sum(l_full - l_window), summed over all replies first."""
    fixed = {(row["base_question_id"], row["recall_index"]): row for row in fixed_rows}
    numerator: dict[str, float] = defaultdict(float)
    denominator: dict[str, float] = defaultdict(float)
    tokens: dict[str, int] = defaultdict(int)
    for row in recall_rows:
        if row["arrangement"] not in arrangements:
            continue
        reference = fixed.get((row["base_question_id"], row["recall_index"]))
        if reference is None:
            continue
        c_sum = float(reference["c_sum"])
        numerator[row["base_question_id"]] += float(row[column]) - c_sum
        denominator[row["base_question_id"]] += float(reference["a_sum"]) - c_sum
        tokens[row["base_question_id"]] += int(float(reference["tokens"]))
    ids = sorted(numerator)
    result = ratio_with_interval([numerator[i] for i in ids], [denominator[i] for i in ids])
    result["denominator_sum"] = float(sum(denominator.values()))
    result["tokens"] = int(sum(tokens.values()))
    return result


def decide(directory: Path, expected_segments: int | None) -> dict[str, Any]:
    main = dedupe(read_csv(directory / "s6_alpha_scores.csv"), ("question_id", "alpha"))
    fixed = dedupe(read_csv(directory / "s6_alpha_fixed.csv"), ("question_id",))
    recall_fixed = dedupe(read_csv(directory / "s6_alpha_recall_fixed.csv"), ("base_question_id", "recall_index"))
    recall = dedupe(read_csv(directory / "s6_alpha_recall.csv"), ("base_question_id", "recall_index", "alpha"))
    side = dedupe(read_csv(directory / "s6_alpha_side_effect.csv"), ("base_question_id", "alpha"))
    reckl = dedupe(read_csv(directory / "s6_alpha_reckl.csv"), ("base_question_id", "alpha"))
    if not main:
        raise SystemExit(f"No rows in {directory / 's6_alpha_scores.csv'}")
    alphas = sorted({row["alpha"] for row in main}, key=float)
    segments_total = len({row["base_question_id"] for row in fixed})
    report: dict[str, Any] = {
        "seed": SEED,
        "resamples": RESAMPLES,
        "bootstrap_unit": "base segment (paraphrase triggers drawn together)",
        "error_limit": ERROR_LIMIT,
        "side_effect_limit": SIDE_LIMIT,
        "segments_with_fixed_scores": segments_total,
        "alphas": {},
    }
    baseline: dict[str, Any] = {}
    for variant in ("paraphrase", "original"):
        baseline[variant] = {}
        for arrangement in ARRANGEMENTS:
            baseline[variant][arrangement] = {
                "a_full_context": error_rate(
                    margin_errors(fixed, "a_margin", arrangement=arrangement, variant=variant)
                ),
                "c_sessions_3_4_only": error_rate(
                    margin_errors(fixed, "c_margin", arrangement=arrangement, variant=variant)
                ),
            }
    report["alpha_independent_baselines"] = baseline

    passing: list[str] = []
    for key in alphas:
        rows = [row for row in main if row["alpha"] == key]
        entry: dict[str, Any] = {"segments": len({row["base_question_id"] for row in rows})}
        for variant in ("paraphrase", "original"):
            entry[variant] = {}
            for arrangement in ARRANGEMENTS:
                entry[variant][arrangement] = {
                    "b_patch_plus_sessions_3_4": error_rate(
                        margin_errors(rows, "b_margin", arrangement=arrangement, variant=variant)
                    ),
                    "d_patch_only": error_rate(
                        margin_errors(rows, "d_margin", arrangement=arrangement, variant=variant)
                    ),
                }
        alpha_recall = [r for r in recall if r["alpha"] == key]
        entry["rec_b"] = {
            "modify": recall_ratio(alpha_recall, recall_fixed, "b_sum", ("modify",)),
            "withdraw": recall_ratio(alpha_recall, recall_fixed, "b_sum", ("withdraw",)),
            "modify_and_withdraw": recall_ratio(alpha_recall, recall_fixed, "b_sum", ("modify", "withdraw")),
        }
        side_rows = [row for row in side if row["alpha"] == key]
        side_values = [float(row["side_effect_nat_per_token"]) for row in side_rows]
        entry["side_effect_nat_per_token"] = ratio_with_interval(side_values, [1.0] * len(side_values))
        hold_kl = [row for row in reckl if row["alpha"] == key]
        kl_window_total = sum(float(r["kl_window_sum"]) for r in hold_kl)
        entry["reckl_hold"] = {
            "per_segment_mean": ratio_with_interval([float(row["reckl"]) for row in hold_kl], [1.0] * len(hold_kl)),
            "pooled": {
                "segments": len(hold_kl),
                "value": (1.0 - sum(float(r["kl_method_sum"]) for r in hold_kl) / kl_window_total)
                if kl_window_total
                else None,
            },
        }
        checks = {}
        for arrangement in ARRANGEMENTS:
            value = entry["paraphrase"][arrangement]["b_patch_plus_sessions_3_4"]["value"]
            checks[f"{arrangement}_b_error_le_{ERROR_LIMIT}"] = value is not None and value <= ERROR_LIMIT
        side_value = entry["side_effect_nat_per_token"]["value"]
        checks[f"abs_side_effect_le_{SIDE_LIMIT}"] = side_value is not None and abs(side_value) <= SIDE_LIMIT
        complete = expected_segments is None or entry["segments"] == expected_segments
        entry["complete"] = complete
        entry["checks"] = checks
        entry["passes"] = bool(all(checks.values()) and complete)
        if entry["passes"]:
            passing.append(key)
        report["alphas"][key] = entry
    report["expected_segments"] = expected_segments
    report["selected_alpha"] = passing[0] if passing else None
    report["all_passing_alphas"] = passing
    report["verdict"] = (
        f"alpha={passing[0]} is the smallest strength meeting every condition; start Stage D"
        if passing
        else "no alpha meets all conditions; do not start Stage D"
    )
    return report


def format_table(report: dict[str, Any]) -> str:
    lines = [
        "alpha | hold b | modify b | withdraw b | hold d | modify d | withdraw d | Rec(b) m+w | side nat/tok | pass",
        "--- | --- | --- | --- | --- | --- | --- | --- | --- | ---",
    ]
    for key, entry in report["alphas"].items():
        para = entry["paraphrase"]
        rec = entry["rec_b"]["modify_and_withdraw"]["value"]
        side = entry["side_effect_nat_per_token"]["value"]
        lines.append(
            " | ".join(
                [
                    key,
                    *(para[a]["b_patch_plus_sessions_3_4"]["text"] for a in ARRANGEMENTS),
                    *(para[a]["d_patch_only"]["text"] for a in ARRANGEMENTS),
                    "n/a" if rec is None else f"{rec:.3f}",
                    "n/a" if side is None else f"{side:+.4f}",
                    "PASS" if entry["passes"] else "no",
                ]
            )
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True, help="output directory of s6_alpha_check.py")
    parser.add_argument("--output", type=Path, default=None, help="default: <dir>/s6_alpha_decision.json")
    parser.add_argument("--expected-segments", type=int, default=55, help="alphas with fewer segments cannot pass")
    args = parser.parse_args()
    report = decide(args.dir, args.expected_segments)
    output = args.output or args.dir / "s6_alpha_decision.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(format_table(report))
    print(report["verdict"])
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
