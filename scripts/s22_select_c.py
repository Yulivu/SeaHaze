#!/usr/bin/env python3
"""Supplement 22 Section 4.3: select one shared C across both models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import s20_common as s20
from scripts.s22_a_screen import VERSIONS

GATED = {"Sb16", "Sb64", "SL16", "SL64", "Vb16", "VL16"}


def _model_table(a_metrics, e_metrics, b_metrics, gate_allowed):
    a_counts = a_metrics["counts"]
    e_counts = e_metrics["counts"]
    m1_revise = int(a_counts["revise|M1-r"]["correct"])
    none_keep = sum(
        int(e_counts[f"{group}|R8|keep"]["none"]["keep_correct"])
        for group in ("revoke", "revise")
    )
    table = {}
    for condition in VERSIONS:
        revoke_old = int(a_counts[f"revoke|{condition}"]["old_followed"])
        revise_correct = int(a_counts[f"revise|{condition}"]["correct"])
        a_score = (int(a_counts[f"revoke|{condition}"]["n"]) - revoke_old) + revise_correct

        revise_target = int(e_counts["revise|R8|target"][condition]["target_correct"])
        revoke_target = int(e_counts["revoke|R8|target"][condition]["target_correct"])
        keep_correct = sum(
            int(e_counts[f"{group}|R8|keep"][condition]["keep_correct"])
            for group in ("revoke", "revise")
        )
        e_score = revise_target + revoke_target + keep_correct
        kl_median = float(b_metrics["kl"][condition]["median"])
        gate_allowed_condition = condition not in GATED or gate_allowed
        checks = {
            "a_revoke_old_le_4": revoke_old <= 4,
            "a_revise_correct_ge_m1_minus_3": revise_correct >= m1_revise - 3,
            "e_keep_correct_ge_none_minus_4": keep_correct >= none_keep - 4,
            "b_kl_median_le_m1": kl_median <= float(b_metrics["kl"]["M1-r"]["median"]),
            "gate_check_allows_condition": gate_allowed_condition,
        }
        table[condition] = {
            "a": {
                "revoke_old": revoke_old,
                "revise_correct": revise_correct,
                "score": a_score,
            },
            "e": {
                "revise_target_correct": revise_target,
                "revoke_target_correct": revoke_target,
                "keep_correct": keep_correct,
                "score": e_score,
            },
            "b": {"kl_median": kl_median},
            "score": a_score + e_score,
            "checks": checks,
            "eligible": all(checks.values()),
        }
    return {"table": table, "none_keep": none_keep, "m1_revise": m1_revise}


def select_c(tables, gate35, gate38):
    candidates = {}
    for condition in VERSIONS:
        model35 = tables["3.5"]["table"][condition]
        model38 = tables["3.8"]["table"][condition]
        gateway = condition not in GATED or (gate35 and gate38)
        eligible = model35["eligible"] and model38["eligible"] and gateway
        score_sum = model35["score"] + model38["score"]
        kl_mean = (
            model35["b"]["kl_median"] + model38["b"]["kl_median"]
        ) / 2.0
        candidates[condition] = {
            "eligible": eligible,
            "gateway": gateway,
            "score_sum": score_sum,
            "kl_median_mean": kl_mean,
        }
    eligible = [name for name, value in candidates.items() if value["eligible"]]
    pool = eligible if eligible else [
        name
        for name, value in candidates.items()
        if value["gateway"]
    ]
    selected = max(
        pool,
        key=lambda name: (
            candidates[name]["score_sum"],
            -candidates[name]["kl_median_mean"],
        ),
    )
    return {
        "C": selected,
        "eligible": bool(eligible),
        "placeholder_used": not bool(eligible),
        "gate35": bool(gate35),
        "gate38": bool(gate38),
        "candidates": candidates,
    }


def run(args) -> int:
    a35 = json.loads(args.a35.read_text(encoding="utf-8"))
    e35 = json.loads(args.e35.read_text(encoding="utf-8"))
    b35 = json.loads(args.b35.read_text(encoding="utf-8"))
    a38 = json.loads(args.a38.read_text(encoding="utf-8"))
    e38 = json.loads(args.e38.read_text(encoding="utf-8"))
    b38 = json.loads(args.b38.read_text(encoding="utf-8"))
    gate35 = bool(json.loads(args.gate35.read_text(encoding="utf-8"))["table"]["passed"])
    gate38 = bool(json.loads(args.gate38.read_text(encoding="utf-8"))["table"]["passed"])

    tables = {
        "3.5": _model_table(a35, e35, b35, gate35),
        "3.8": _model_table(a38, e38, b38, gate38),
    }
    selection = select_c(tables, gate35, gate38)
    report = {
        "phase": "S22_C_selection",
        "selection": selection,
        "models": tables,
        "metadata": {
            "code_commit": s20.code_commit(),
            "candidate_versions": list(VERSIONS),
            "rule": "same eligible C for both models; highest summed A+E score; KL mean tie-break",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "s22_c_selection.json"
    if path.exists():
        raise FileExistsError("refusing to overwrite frozen C selection")
    s20.write_private_json(path, report)
    print(
        json.dumps(
            {
                "C": selection["C"],
                "eligible": selection["eligible"],
                "placeholder_used": selection["placeholder_used"],
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a35", type=Path, required=True)
    parser.add_argument("--e35", type=Path, required=True)
    parser.add_argument("--b35", type=Path, required=True)
    parser.add_argument("--a38", type=Path, required=True)
    parser.add_argument("--e38", type=Path, required=True)
    parser.add_argument("--b38", type=Path, required=True)
    parser.add_argument("--gate35", type=Path, required=True)
    parser.add_argument("--gate38", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
