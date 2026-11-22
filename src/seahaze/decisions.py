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
    checks = {
        f"effective_n_ge_{min_effective_n}": effective_n >= min_effective_n,
        "stale_rate_ge_0.15": stale_rate >= 0.15,
        "interval_low_ge_0.08": stale_low >= 0.08,
    }
    return {"checks": checks, "passed": all(checks.values())}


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
    difference_high_vs_full: float,
    difference_high_vs_accumulate: float,
    difference_high_vs_nullspace: float,
    directional_recovery_mean: float,
    accumulate_recovery_mean: float,
    recovery_difference_low_vs_no_prior: float,
) -> dict[str, object]:
    checks = {
        "stale_lower_than_full": difference_high_vs_full < 0,
        "stale_lower_than_accumulate": difference_high_vs_accumulate < 0,
        "stale_lower_than_nullspace": difference_high_vs_nullspace < 0,
        "recovery_within_0.05_of_accumulate": (directional_recovery_mean >= accumulate_recovery_mean - 0.05),
        "recovery_above_no_prior": recovery_difference_low_vs_no_prior > 0,
    }
    return {"checks": checks, "passed": all(checks.values())}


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
