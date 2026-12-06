"""Frozen script gates for ReSet week one."""

from __future__ import annotations

from collections import Counter


def s4_gate(dev_items: list[dict], demo_items: list[dict]) -> dict:
    cells = Counter((item["reset_type"], item["operation"]) for item in demo_items)
    sparse = {f"{key[0]}:{key[1]}": count for key, count in cells.items() if count < 3}
    return {
        "dev_total": len(dev_items),
        "dev_ok": len(dev_items) >= 1_200,
        "demo_cells": len(cells),
        "sparse_cells": sparse,
        "demo_ok": not sparse,
        "pass": len(dev_items) >= 1_200 and not sparse,
    }


def s6a_decision(none_score: float, v4_score: float, given_score: float, *, delta: float = 0.15) -> dict:
    if v4_score >= none_score + delta:
        mode = "full"
        reason = "v4_gain"
    elif given_score >= none_score + delta:
        mode = "full"
        reason = "detection_gap"
    else:
        mode = "reduced"
        reason = "push_gap"
    return {"mode": mode, "reason": reason, "v4_gain": v4_score - none_score, "given_gain": given_score - none_score}


def s9_gate(
    *,
    ji_degenerate_rate: float,
    ji_changed_correct: int,
    ji_changed_n: int,
    ji_keep_correct: int,
    ji_keep_n: int,
    dev2_target_total: int,
    dev2_target_n: int,
) -> dict:
    checks = {
        "degenerate": ji_degenerate_rate <= 0.12,
        "changed": ji_changed_correct >= 120 and ji_changed_n == 134,
        "keep": ji_keep_correct >= 59 and ji_keep_n == 67,
        "dev2": dev2_target_total >= 174 and dev2_target_n == 228,
    }
    return {"checks": checks, "pass": all(checks.values())}


def mark_unmeasurable(keep_correct: int, keep_n: int, *, threshold: float = 0.80) -> dict:
    rate = keep_correct / keep_n if keep_n else 0.0
    return {"keep_rate": rate, "measurable": rate >= threshold}
