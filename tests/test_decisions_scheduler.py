from __future__ import annotations

from seahaze.decisions import stage_a_decision, stage_d_decision
from seahaze.gpu_scheduler import GPUStatus, select_allowed_gpu


def gpu(
    index: int,
    *,
    used: int = 14,
    pids: tuple[int, ...] = (),
) -> GPUStatus:
    return GPUStatus(
        index=index,
        uuid=f"GPU-{index}",
        memory_used_mib=used,
        memory_total_mib=97_887,
        utilization_percent=0,
        compute_pids=pids,
    )


def test_stage_a_effective_threshold_is_20():
    passed = stage_a_decision(effective_n=20, stale_rate=0.2, stale_low=0.09)
    failed = stage_a_decision(effective_n=19, stale_rate=0.2, stale_low=0.09)
    gray = stage_a_decision(effective_n=20, stale_rate=0.12, stale_low=0.04)
    below_gray = stage_a_decision(effective_n=20, stale_rate=0.09, stale_low=0.04)
    assert passed["passed"]
    assert not failed["passed"]
    assert "effective_n_ge_20" in passed["checks"]
    assert gray["gray"] and gray["continue_pipeline"] and not gray["passed"]
    assert not below_gray["continue_pipeline"]


def test_scheduler_never_selects_forbidden_or_busy_gpu():
    selected = select_allowed_gpu(
        [
            gpu(0, used=20_000, pids=(123,)),
            gpu(1),
            gpu(2),
            gpu(3),
        ]
    )
    assert selected.index == 1


def test_scheduler_waits_when_allowed_gpus_busy():
    statuses = [
        gpu(0, used=20_000, pids=(123,)),
        gpu(1, used=14, pids=(456,)),
        gpu(2),
    ]
    try:
        select_allowed_gpu(statuses, allow_shared=False)
    except RuntimeError as exc:
        assert "No allowed GPU" in str(exc)
    else:
        raise AssertionError("Scheduler should not select a busy or forbidden GPU")


def test_scheduler_can_share_allowed_gpu_with_headroom():
    selected = select_allowed_gpu(
        [
            gpu(0, used=20_000, pids=(123,)),
            gpu(1, used=30_000, pids=(456,)),
        ],
        min_free_mib=24_000,
        allow_shared=True,
    )
    assert selected.index == 1


def test_batch_one_d_gate_can_pass_on_rules():
    decision = stage_d_decision(
        stale_difference_high_vs_full=float("nan"),
        stale_difference_high_vs_accumulate=float("nan"),
        stale_difference_high_vs_nullspace=float("nan"),
        stale_difference_high_vs_independent_add=float("nan"),
        no_prior_recovery_mean=0.0,
        accumulate_recovery_mean=0.0,
        rules_error_difference_high_vs_full=-0.01,
    )
    assert decision["d_r_passed"]
    assert decision["passed"]
