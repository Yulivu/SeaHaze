from __future__ import annotations

from seahaze.decisions import stage_a_decision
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
    assert passed["passed"]
    assert not failed["passed"]
    assert "effective_n_ge_20" in passed["checks"]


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
        select_allowed_gpu(statuses)
    except RuntimeError as exc:
        assert "No free allowed GPU" in str(exc)
    else:
        raise AssertionError("Scheduler should not select a busy or forbidden GPU")
