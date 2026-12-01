from __future__ import annotations

from scripts.s22_e_screen import CONDITIONS, R_COUNT


def test_e_screen_uses_full_condition_set_at_r8():
    assert R_COUNT == 8
    assert len(CONDITIONS) == 15
    assert CONDITIONS[-1] == "VL16"
