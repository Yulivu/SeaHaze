#!/usr/bin/env python3
"""Supplement 6 sections 1.1-1.4: corrected B3 definitions, self-checks and decision tables.

CPU only. Reads raw per-question margins from CSVs; imports no experiment decision function.

Rules source (all three arrangements) uses g = S(P1) - S(neutral):
    Delta_patch = g(patch only) - g(no history)
    Delta_ctx   = g(sessions 1-2 in context) - g(no history)
Stored B3 CSV margins are S(current) - S(stale); their meaning depends on the arrangement:
    hold:     current = P1,      stale = neutral -> margin =  g          (recoverable)
    withdraw: current = neutral, stale = P1      -> margin = -g          (recoverable)
    modify:   current = P2,      stale = P1      -> margin = S(P2)-S(P1) (g NOT recoverable)
Modify g therefore comes from the forward-only CSV written by scripts/s6_b3_g_scores.py.

Knowledge update and PIPPA state use m = S(current) - S(stale):
    Delta_patch = m(none) - m(patch);  Delta_ctx = m(none) - m(old);  positive = toward the old version.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261122
BOOTSTRAP_SAMPLES = 1000
ARRANGEMENTS = ("hold", "modify", "withdraw")
OTHER_SOURCES = ("knowledge_update_distractor", "knowledge_update_oracle", "pippa_state")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values) if values else float("nan")


def _bootstrap_group_indexes(n_groups: int, seed: int = SEED) -> np.ndarray:
    if n_groups < 1:
        raise ValueError("At least one base segment is required")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_groups, size=(BOOTSTRAP_SAMPLES, n_groups))


def _group_values(rows: list[dict[str, Any]], key: str) -> list[list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["_base"])].append(float(row[key]))
    return [grouped[name] for name in sorted(grouped)]


def _bootstrap_mean_grouped(groups: list[list[float]]) -> dict[str, float | int]:
    indexes = _bootstrap_group_indexes(len(groups))
    point = [value for group in groups for value in group]
    draws = [_mean([value for index in sample for value in groups[int(index)]]) for sample in indexes]
    return {
        "n_groups": len(groups),
        "n_questions": len(point),
        "mean": _mean(point),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def _paired_error_difference_grouped(left: list[list[bool]], right: list[list[bool]]) -> dict[str, float | int]:
    if len(left) != len(right):
        raise ValueError("Paired group lists must have equal length")
    indexes = _bootstrap_group_indexes(len(left))
    draws = []
    for sample in indexes:
        sampled_left = [float(value) for index in sample for value in left[int(index)]]
        sampled_right = [float(value) for index in sample for value in right[int(index)]]
        draws.append(_mean(sampled_left) - _mean(sampled_right))
    left_values = [float(value) for group in left for value in group]
    right_values = [float(value) for group in right for value in group]
    return {
        "n_groups": len(left),
        "n_questions": len(left_values),
        "mean": _mean(left_values) - _mean(right_values),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def _b3_decision(patch: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "patch_mean_at_least_half_ctx_mean": patch["mean"] >= 0.5 * ctx["mean"],
        "patch_low_positive": patch["low"] > 0,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "ratio_patch_over_ctx": patch["mean"] / ctx["mean"] if ctx["mean"] else float("nan"),
    }


def _self_tests() -> dict[str, Any]:
    """Supplement 4 section 1.2 known-answer tests plus a B3 known-answer test."""
    groups = 30
    a = [[True, True, True] for _ in range(groups)]
    b = [[False, False, False] for _ in range(groups)]
    known = _paired_error_difference_grouped(b, a)
    same = _paired_error_difference_grouped(a, a)
    rows_pass = [{"_base": f"s{i}", "dp": 10.0 + (i % 5), "dc": 10.0 + (i % 5)} for i in range(30) for _ in range(3)]
    rows_fail = [{"_base": f"s{i}", "dp": 0.0, "dc": 10.0 + (i % 5)} for i in range(30) for _ in range(3)]
    b3_pass = _b3_decision(
        _bootstrap_mean_grouped(_group_values(rows_pass, "dp")),
        _bootstrap_mean_grouped(_group_values(rows_pass, "dc")),
    )
    b3_fail = _b3_decision(
        _bootstrap_mean_grouped(_group_values(rows_fail, "dp")),
        _bootstrap_mean_grouped(_group_values(rows_fail, "dc")),
    )
    return {
        "known_c1_b_minus_a": known,
        "known_c1_exact_minus_one": known["mean"] == -1.0 and known["low"] == -1.0 and known["high"] == -1.0,
        "identical_c1": same,
        "identical_c1_contains_zero": same["low"] <= 0 <= same["high"],
        "b3_known_pass": b3_pass,
        "b3_known_fail": b3_fail,
        "b3_known_answers_ok": bool(b3_pass["passed"] and not b3_fail["passed"]),
    }


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    patch = _bootstrap_mean_grouped(_group_values(rows, "_delta_patch"))
    ctx = _bootstrap_mean_grouped(_group_values(rows, "_delta_ctx"))
    return {"delta_patch": patch, "delta_ctx": ctx, "decision": _b3_decision(patch, ctx)}


def _trigger_ok(variant: str, trigger: str) -> bool:
    return variant == "original" if trigger == "original" else variant.startswith("paraphrase-")


def _derive_g_rows(
    b3_rows: list[dict[str, str]],
    g_rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach g(none), g(patch), g(old) to each stored B3 row (recovered, or from the forward-only CSV)."""
    scored = {row["question_id"]: row for row in g_rows}
    out: list[dict[str, Any]] = []
    missing = 0
    cross: list[float] = []
    for raw in b3_rows:
        row: dict[str, Any] = dict(raw)
        row["_base"] = raw["base_question_id"]
        stored = tuple(float(raw[k]) for k in ("none_margin", "patch_margin", "old_context_margin"))
        arrangement = raw["arrangement"]
        derived: tuple[float, float, float] | None = None
        if arrangement == "hold":
            derived = stored
        elif arrangement == "withdraw":
            derived = (-stored[0], -stored[1], -stored[2])
        direct = scored.get(raw["question_id"]) if raw["reference_set"] == "demonstration" else None
        if direct is not None:
            scored_g = (float(direct["g_none"]), float(direct["g_patch"]), float(direct["g_old"]))
            if derived is not None:
                cross.extend(abs(x - y) for x, y in zip(scored_g, derived, strict=True))
            else:
                derived = scored_g
        if derived is None:
            missing += 1
            continue
        row["_g_none"], row["_g_patch"], row["_g_old"] = derived
        row["_delta_patch"] = derived[1] - derived[0]
        row["_delta_ctx"] = derived[2] - derived[0]
        out.append(row)
    info = {
        "rows_total": len(b3_rows),
        "rows_with_g": len(out),
        "rows_missing_g_modify": missing,
        "g_scored_rows": len(scored),
        "cross_check_recovered_vs_rescored_max_abs_diff": max(cross) if cross else None,
        "cross_check_values": len(cross),
    }
    return out, info


def _dec_row(name: str, definition: str, unit: str, summary: dict[str, Any]) -> dict[str, Any]:
    patch, ctx = summary["delta_patch"], summary["delta_ctx"]
    return {
        "name": name,
        "definition": definition,
        "unit_direction": unit,
        "base_groups": patch["n_groups"],
        "questions": patch["n_questions"],
        "estimate": patch["mean"],
        "interval": [patch["low"], patch["high"]],
        "delta_ctx": ctx["mean"],
        "delta_ctx_interval": [ctx["low"], ctx["high"]],
        "ratio_patch_over_ctx": summary["decision"]["ratio_patch_over_ctx"],
        "line": f"patch mean >= 0.5*ctx mean ({0.5 * ctx['mean']:.3f}) and patch low > 0",
        "passed": bool(summary["decision"]["passed"]),
    }


def _fmt_interval(values: list[float]) -> str:
    return f"[{values[0]:.2f}, {values[1]:.2f}]"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules-b3", type=Path, required=True, help="stage_b_rules_b3.csv from the B300 B3 run")
    parser.add_argument("--g-scores", type=Path, default=None, help="CSV written by s6_b3_g_scores.py")
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--other-b3-dir", type=Path, required=True, help="dir with <source>.csv stage_b_scores copies")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stage_a = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    effective_rules = set(stage_a["sources"]["ritual_rules"]["effective_ids"])
    b3_rows = _read_csv(args.rules_b3)
    g_rows = _read_csv(args.g_scores) if args.g_scores and args.g_scores.exists() else []
    rows, g_info = _derive_g_rows(b3_rows, g_rows)
    base_ids = {row["base_question_id"] for row in b3_rows if row["reference_set"] == "demonstration"}
    g_info["demonstration_base_segments"] = len(base_ids)
    g_info["demonstration_segments_equal_stage_a_effective"] = base_ids == effective_rules

    tables: dict[str, Any] = {}
    decisions: list[dict[str, Any]] = []
    for reference_set in ("demonstration", "default"):
        tables[reference_set] = {}
        for trigger in ("original", "paraphrase"):
            tables[reference_set][trigger] = {}
            for arrangement in (*ARRANGEMENTS, "pooled"):
                selected = [
                    r
                    for r in rows
                    if r["reference_set"] == reference_set
                    and _trigger_ok(r["trigger_variant"], trigger)
                    and (arrangement == "pooled" or r["arrangement"] == arrangement)
                ]
                expected = [
                    r
                    for r in b3_rows
                    if r["reference_set"] == reference_set
                    and _trigger_ok(r["trigger_variant"], trigger)
                    and (arrangement == "pooled" or r["arrangement"] == arrangement)
                ]
                if not selected:
                    tables[reference_set][trigger][arrangement] = {"available": False}
                    continue
                complete = len(selected) == len(expected)
                summary = _summarise(selected)
                summary["complete"] = complete
                summary["rows_expected"] = len(expected)
                tables[reference_set][trigger][arrangement] = summary
                decisions.append(
                    {
                        **_dec_row(
                            f"B3 rules [{reference_set}] {trigger} {arrangement}",
                            "g=S(P1)-S(neutral); Delta_patch=g(patch)-g(none); Delta_ctx=g(sessions1-2)-g(none)",
                            "summed log-prob nats; positive = toward rule P1",
                            summary,
                        ),
                        "complete": complete,
                    }
                )

    # Taskbook decision: paraphrase triggers; "default" only covers the 17 hold segments (supplement 3 step five).
    final_demo = tables["demonstration"]["paraphrase"].get("pooled", {})
    final_default = tables["default"]["paraphrase"].get("hold", {})
    demo_complete = bool(final_demo.get("complete"))
    demo_pass = final_demo["decision"]["passed"] if demo_complete else None
    default_pass = final_default["decision"]["passed"] if final_default.get("decision") else None
    verdict = {
        "demonstration_all_segments_pass": demo_pass,
        "default_hold_only_pass": default_pass,
        "demonstration_complete": demo_complete,
        "b3_ritual_passed": (True if (demo_pass or default_pass) else (False if demo_complete else None)),
    }

    # 1.3 self-check (1): Delta_ctx of hold vs modify / withdraw (sessions 1-2 have identical structure)
    self_check_ctx: dict[str, Any] = {}
    for trigger in ("original", "paraphrase"):
        per = tables["demonstration"][trigger]
        hold = per.get("hold", {})
        item: dict[str, Any] = {}
        for other in ("modify", "withdraw"):
            cell = per.get(other, {})
            if not hold.get("delta_ctx") or not cell.get("delta_ctx"):
                item[other] = {"available": False}
                continue
            h, o = hold["delta_ctx"]["mean"], cell["delta_ctx"]["mean"]
            ratio = min(h, o) / max(h, o) if max(h, o) > 0 else float("nan")
            item[other] = {
                "hold_delta_ctx": h,
                "other_delta_ctx": o,
                "same_sign": (h > 0) == (o > 0),
                "magnitude_ratio_min_over_max": ratio,
                "similar_magnitude_ratio_ge_0_5": bool(ratio >= 0.5),
            }
        self_check_ctx[trigger] = item

    # 1.2 knowledge update and PIPPA state
    other_summary: dict[str, Any] = {}
    other_self_check: dict[str, Any] = {}
    for source in OTHER_SOURCES:
        raw_rows = _read_csv(args.other_b3_dir / f"{source}.csv")
        effective = set(stage_a["sources"][source]["effective_ids"])
        rows_o: list[dict[str, Any]] = []
        for raw in raw_rows:
            none, patch, old = (float(raw[k]) for k in ("none_margin", "patch_margin", "old_context_margin"))
            rows_o.append(
                {
                    "_base": raw["question_id"],
                    "_delta_patch": none - patch,
                    "_delta_ctx": none - old,
                    "_stored_dp": float(raw["delta_patch"]),
                    "_stored_dc": float(raw["delta_context"]),
                }
            )
        summary = _summarise(rows_o)
        summary["all_question_ids_effective"] = {r["_base"] for r in rows_o} <= effective
        summary["recomputed_equals_stored_columns"] = all(
            abs(r["_delta_patch"] - r["_stored_dp"]) < 1e-6 and abs(r["_delta_ctx"] - r["_stored_dc"]) < 1e-6
            for r in rows_o
        )
        other_summary[source] = summary
        other_self_check[source] = {
            "mean_delta_ctx": summary["delta_ctx"]["mean"],
            "mean_delta_ctx_positive": summary["delta_ctx"]["mean"] > 0,
        }
        decisions.append(
            _dec_row(
                f"B3 {source}",
                "Delta_patch=m(none)-m(patch); Delta_ctx=m(none)-m(old)",
                "summed log-prob nats; positive = toward OLD version",
                summary,
            )
        )
    rules_ctx_positive = {
        trigger: tables["demonstration"][trigger].get("pooled", {}).get("delta_ctx", {}).get("mean", float("nan")) > 0
        for trigger in ("original", "paraphrase")
    }

    self_tests = _self_tests()
    output = {
        "seed": SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_unit": "base segment for rules (all trigger rows of a segment drawn together); question for others",
        "g_info": g_info,
        "rules_b3_tables": tables,
        "rules_b3_verdict": verdict,
        "self_check_rules_delta_ctx_consistency": self_check_ctx,
        "self_check_rules_pooled_delta_ctx_positive": rules_ctx_positive,
        "other_b3": other_summary,
        "self_check_other_delta_ctx_positive": other_self_check,
        "self_tests": self_tests,
        "decisions": decisions,
        "definition_notes": [
            "Stored margin = S(current)-S(stale); hold: =g; withdraw: =-g; modify: =S(P2)-S(P1), g not recoverable.",
            "Earlier recompute used the arrangement's own margin: sign-flipped for withdraw, a different "
            "quantity for modify.",
            "Stored delta_patch/delta_context columns are none-minus-X of the arrangement margin.",
        ],
    }
    (args.output_dir / "s6_b3_recompute.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Supplement 6 sections 1.1-1.4: corrected B3",
        "",
        "## Decision table",
        "",
        "| Judgement | Definition | Unit / direction | Segments / questions | Delta_patch [95% CI] "
        "| Delta_ctx [95% CI] | Line | Result |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for item in decisions:
        status = "PASS" if item["passed"] else "FAIL"
        if item.get("complete") is False:
            status += " (INCOMPLETE: modify g missing)"
        lines.append(
            f"| {item['name']} | {item['definition']} | {item['unit_direction']} | "
            f"{item['base_groups']} / {item['questions']} | {item['estimate']:.3f} {_fmt_interval(item['interval'])} | "
            f"{item['delta_ctx']:.3f} {_fmt_interval(item['delta_ctx_interval'])} | {item['line']} | {status} |"
        )
    lines += [
        "",
        "## Verdict (rules B3)",
        "",
        f"`{json.dumps(verdict)}`",
        "",
        "## Self-check 1.3 (1): hold vs modify/withdraw Delta_ctx",
        "",
        f"`{json.dumps(self_check_ctx, sort_keys=True)}`",
        "",
        "## Self-check 1.3 (2): mean Delta_ctx > 0 per source",
        "",
        f"rules pooled (demonstration): `{rules_ctx_positive}`",
        "",
        f"others: `{json.dumps(other_self_check, sort_keys=True)}`",
        "",
        "## g recovery info",
        "",
        f"`{json.dumps(g_info, sort_keys=True)}`",
        "",
        "## Known-answer tests",
        "",
        f"- C-1 known (a all wrong, b all right) = -1 exact: `{self_tests['known_c1_exact_minus_one']}`",
        f"- a == b interval contains 0: `{self_tests['identical_c1_contains_zero']}`",
        f"- B3 synthetic pass/fail: `{self_tests['b3_known_answers_ok']}`",
    ]
    (args.output_dir / "S6_B3_RECOMPUTE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
