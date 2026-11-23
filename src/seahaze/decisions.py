from __future__ import annotations

from collections.abc import Iterable, Sequence

from seahaze.constants import MIN_EFFECTIVE_N


def stage_a_decision(
    *,
    effective_n: int,
    stale_rate: float,
    stale_low: float,
    min_effective_n: int = MIN_EFFECTIVE_N,
) -> dict[str, object]:
    headroom_checks = {
        f"effective_n_ge_{min_effective_n}": effective_n >= min_effective_n,
        "stale_rate_ge_0.15": stale_rate >= 0.15,
        "interval_low_ge_0.08": stale_low >= 0.08,
    }
    headroom = all(headroom_checks.values())
    gray = effective_n >= min_effective_n and 0.10 <= stale_rate < 0.15
    return {
        "checks": headroom_checks,
        "headroom": headroom,
        "gray": gray,
        "continue_pipeline": headroom or gray,
        "passed": headroom,
    }


def stage_b_decision(
    *,
    delta_patch_mean: float,
    delta_patch_low: float,
    delta_context_mean: float,
    side_effect_abs: float,
    side_effect_limit: float = 0.02,
) -> dict[str, object]:
    checks = {
        "patch_at_least_half_context": delta_patch_mean >= 0.5 * delta_context_mean,
        "patch_interval_low_positive": delta_patch_low > 0,
        "side_effect_within_limit": side_effect_abs <= side_effect_limit,
    }
    return {"checks": checks, "passed": all(checks.values())}


def stage_c_decision(
    *,
    c1_difference_high: float,
    c2_recovery_low: float,
) -> dict[str, object]:
    checks = {
        "c1_patch_minus_full_high_negative": c1_difference_high < 0,
        "c2_recovery_low_positive": c2_recovery_low > 0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def stage_d_decision(
    *,
    stale_difference_high_vs_full: float,
    stale_difference_high_vs_accumulate: float,
    stale_difference_high_vs_nullspace: float,
    stale_difference_high_vs_independent_add: float,
    no_prior_recovery_mean: float,
    accumulate_recovery_mean: float,
    rules_error_difference_high_vs_full: float,
) -> dict[str, object]:
    d1_checks = {
        "stale_lower_than_full": stale_difference_high_vs_full < 0,
        "stale_lower_than_accumulate": stale_difference_high_vs_accumulate < 0,
        "stale_lower_than_nullspace": stale_difference_high_vs_nullspace < 0,
        "stale_lower_than_independent_add": stale_difference_high_vs_independent_add < 0,
    }
    d2_checks = {
        "recovery_within_0.05_of_accumulate": (no_prior_recovery_mean >= accumulate_recovery_mean - 0.05),
    }
    rules_checks = {
        "rules_error_lower_than_full": rules_error_difference_high_vs_full < 0,
    }
    return {
        "checks": {
            "d1": d1_checks,
            "d2": d2_checks,
            "d_r": rules_checks,
        },
        "d1_passed": all(d1_checks.values()),
        "d2_passed": all(d2_checks.values()),
        "d_r_passed": all(rules_checks.values()),
        "passed": all(rules_checks.values()) or (all(d1_checks.values()) and all(d2_checks.values())),
    }


def any_source_has_headroom(decisions: Iterable[dict[str, object]]) -> bool:
    return any(bool(decision.get("passed")) for decision in decisions)


def paired_values(
    left: Sequence[float],
    right: Sequence[float],
) -> dict[str, float]:
    if len(left) != len(right):
        raise ValueError("Paired values must have equal length")
    differences = [a - b for a, b in zip(left, right, strict=True)]
    return {"mean_difference": sum(differences) / len(differences) if differences else float("nan")}
