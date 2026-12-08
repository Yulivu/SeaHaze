from __future__ import annotations

from scripts.reset_p4_behavior_report import _parse_comparison


def test_parse_comparison() -> None:
    assert _parse_comparison("latest:none") == ("latest", "none")
