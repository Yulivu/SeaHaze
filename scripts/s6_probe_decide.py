#!/usr/bin/env python3
"""P0b Supplement 8, section 3.3: pure-CPU decision over the write-strength probe CSVs.

Per tier (P1a, P1b, P2a, P2b, P3; P0 if present) the b error rate (patch + sessions 3-4, paraphrase triggers)
is computed for hold, modify and withdraw from the raw margins (error = margin <= 0, written k/n).

  pass    some tier has hold-b, modify-b and withdraw-b error <= 0.20 and |side effect| <= 0.02
  partial some tier has hold-b error < 0.5 while modify-b and withdraw-b error <= 0.20
          (and is not a pass)
  none    otherwise

Side effect = mean over the tier's patches of the nat/token difference on the generic Alpaca text.
Intervals: 1000 bootstrap resamples, seed 20261122, unit = base segment (its 3 paraphrase triggers together).
Only segments finished for the tier are used; tiers with an unequal number of segments are flagged.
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
HOLD_PARTIAL_LIMIT = 0.5
SIDE_LIMIT = 0.02
ARRANGEMENTS = ("hold", "modify", "withdraw")
TIER_ORDER = ("P0", "P1a", "P1b", "P2a", "P2b", "P3")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dedupe(rows: list[dict[str, str]], key_fields: tuple[str, ...]) -> list[dict[str, str]]:
    latest: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        latest[tuple(row[field] for field in key_fields)] = row
    return list(latest.values())


def ratio_with_interval(numerators: list[float], denominators: list[float]) -> dict[str, Any]:
    num = np.asarray(numerators, dtype=float)
    den = np.asarray(denominators, dtype=float)
    count = int(num.size)
    if count == 0 or float(den.sum()) == 0.0:
        return {"segments": count, "value": None, "low": None, "high": None}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, count, size=(RESAMPLES, count))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = num[draws].sum(axis=1) / den[draws].sum(axis=1)
    ratios = ratios[np.isfinite(ratios)]
    return {
        "segments": count,
        "value": float(num.sum() / den.sum()),
        "low": float(np.quantile(ratios, 0.025)) if ratios.size else None,
        "high": float(np.quantile(ratios, 0.975)) if ratios.size else None,
    }


def error_rate(rows: list[dict[str, str]], column: str, arrangement: str, paraphrase: bool) -> dict[str, Any]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        if row["arrangement"] != arrangement:
            continue
        if row["trigger_variant"].startswith("paraphrase-") != paraphrase:
            continue
        grouped[row["base_question_id"]].append(float(row[column]) <= 0.0)
    ids = sorted(grouped)
    errors = [float(sum(grouped[i])) for i in ids]
    totals = [float(len(grouped[i])) for i in ids]
    result = ratio_with_interval(errors, totals)
    result["k"] = int(sum(errors))
    result["n"] = int(sum(totals))
    result["text"] = f"{result['k']}/{result['n']}"
    return result


def recall(
    rows: list[dict[str, str]], fixed: dict[tuple[str, str], dict[str, str]], arrangements: tuple[str, ...]
) -> dict[str, Any]:
    num: dict[str, float] = defaultdict(float)
    den: dict[str, float] = defaultdict(float)
    for row in rows:
        if row["arrangement"] not in arrangements:
            continue
        reference = fixed.get((row["base_question_id"], row["recall_index"]))
        if reference is None:
            continue
        c_sum = float(reference["c_sum"])
        num[row["base_question_id"]] += float(row["b_sum"]) - c_sum
        den[row["base_question_id"]] += float(reference["a_sum"]) - c_sum
    ids = sorted(num)
    result = ratio_with_interval([num[i] for i in ids], [den[i] for i in ids])
    result["denominator_sum"] = float(sum(den.values()))
    return result


def decide(directory: Path) -> dict[str, Any]:
    fixed = {
        (row["base_question_id"], row["recall_index"]): row for row in read_csv(directory / "s6_alpha_recall_fixed.csv")
    }
    report: dict[str, Any] = {
        "seed": SEED,
        "resamples": RESAMPLES,
        "limits": {"error": ERROR_LIMIT, "hold_partial": HOLD_PARTIAL_LIMIT, "side_effect": SIDE_LIMIT},
        "tiers": {},
    }
    passing: list[str] = []
    partial: list[str] = []
    for tier in TIER_ORDER:
        scores = dedupe(read_csv(directory / f"probe_{tier}_scores.csv"), ("question_id",))
        if not scores:
            continue
        recall_rows = dedupe(read_csv(directory / f"probe_{tier}_recall.csv"), ("base_question_id", "recall_index"))
        summary = dedupe(read_csv(directory / f"probe_{tier}_summary.csv"), ("base_question_id",))
        entry: dict[str, Any] = {
            "segments": {a: len({r["base_question_id"] for r in scores if r["arrangement"] == a}) for a in ARRANGEMENTS}
        }
        for variant, paraphrase in (("paraphrase", True), ("original", False)):
            entry[variant] = {
                a: {
                    "b": error_rate(scores, "b_margin", a, paraphrase),
                    "d": error_rate(scores, "d_margin", a, paraphrase),
                }
                for a in ARRANGEMENTS
            }
        entry["rec_b"] = {
            "modify": recall(recall_rows, fixed, ("modify",)),
            "withdraw": recall(recall_rows, fixed, ("withdraw",)),
            "modify_and_withdraw": recall(recall_rows, fixed, ("modify", "withdraw")),
        }
        side_values = [float(r["side_effect_nat_per_token"]) for r in summary if r["side_effect_nat_per_token"] != ""]
        side = ratio_with_interval(side_values, [1.0] * len(side_values))
        entry["side_effect_nat_per_token"] = side
        entry["patch_frobenius_sum_mean"] = float(np.mean([float(r["frobenius_sum"]) for r in summary]))
        entry["fit_seconds_mean"] = float(np.mean([float(r["fit_seconds"]) for r in summary]))
        entry["reference_seconds_mean"] = float(np.mean([float(r["reference_seconds"]) for r in summary]))
        para = entry["paraphrase"]
        hold_b = para["hold"]["b"]["value"]
        modify_b = para["modify"]["b"]["value"]
        withdraw_b = para["withdraw"]["b"]["value"]
        have_all = None not in (hold_b, modify_b, withdraw_b)
        side_ok = side["value"] is not None and abs(side["value"]) <= SIDE_LIMIT
        is_pass = bool(have_all and max(hold_b, modify_b, withdraw_b) <= ERROR_LIMIT and side_ok)
        is_partial = bool(
            have_all and hold_b < HOLD_PARTIAL_LIMIT and modify_b <= ERROR_LIMIT and withdraw_b <= ERROR_LIMIT
        )
        entry["outcome"] = "pass" if is_pass else ("partial" if is_partial else "none")
        entry["balanced_segments"] = len(set(entry["segments"].values())) == 1
        if tier != "P0":
            (passing if is_pass else partial if is_partial else []).append(tier)
        report["tiers"][tier] = entry
    report["passing_tiers"] = passing
    report["partial_tiers"] = partial
    report["verdict"] = "pass" if passing else ("partial" if partial else "none")
    return report


def table(report: dict[str, Any]) -> str:
    lines = [
        "tier | hold b | modify b | withdraw b | hold d | modify d | withdraw d | Rec(b) m+w | side nat/tok | "
        "|P|_F sum | outcome",
        "--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---",
    ]
    for tier, entry in report["tiers"].items():
        para = entry["paraphrase"]
        rec = entry["rec_b"]["modify_and_withdraw"]["value"]
        side = entry["side_effect_nat_per_token"]["value"]
        lines.append(
            " | ".join(
                [
                    tier,
                    *(para[a]["b"]["text"] for a in ARRANGEMENTS),
                    *(para[a]["d"]["text"] for a in ARRANGEMENTS),
                    "n/a" if rec is None else f"{rec:.3f}",
                    "n/a" if side is None else f"{side:+.4f}",
                    f"{entry['patch_frobenius_sum_mean']:.1f}",
                    entry["outcome"],
                ]
            )
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True, help="output directory of s6_probe.py")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = decide(args.dir)
    if not report["tiers"]:
        raise SystemExit(f"No probe_<tier>_scores.csv rows in {args.dir}")
    output = args.output or args.dir / "s6_probe_decision.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(table(report))
    print(
        f"verdict: {report['verdict']} (pass tiers {report['passing_tiers']}, partial tiers {report['partial_tiers']})"
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
