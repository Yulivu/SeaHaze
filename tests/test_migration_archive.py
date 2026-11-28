from __future__ import annotations

from pathlib import Path

from scripts import build_migration_archive as archive


def test_excludes_only_approved_tensor_payloads():
    assert archive._is_excluded(
        Path("runs/stage_b/b300-b3-rules-recompute-20261124-r1/patch_cache/x.pt"),
        part3_snapshot=False,
    )
    assert archive._is_excluded(
        Path("runs/s11/run/full_vocab_rows/a/b.pt"),
        part3_snapshot=False,
    )
    assert not archive._is_excluded(
        Path("runs/s11/m-u-diagnostic-r1/point-01.pt"),
        part3_snapshot=False,
    )
    assert not archive._is_excluded(
        Path("e0/runs/s12_c_20261126_r1/directions.pt"),
        part3_snapshot=False,
    )


def test_part3_snapshot_excludes_part4_directory():
    assert archive._is_excluded(
        Path("runs/s20_addendum/s20-addendum-20261128-r1/r-preference-light/metrics.json"),
        part3_snapshot=True,
    )
    assert not archive._is_excluded(
        Path("runs/s20_addendum/s20-addendum-20261128-r1/r/s20_r_metrics.json"),
        part3_snapshot=True,
    )
