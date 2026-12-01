from __future__ import annotations

from scripts.s22_b_screen import CONDITIONS


def test_b_screen_has_thirteen_conditions_without_explicit_or_edit():
    assert len(CONDITIONS) == 13
    assert "explicit" not in CONDITIONS
    assert "edit" not in CONDITIONS
    assert CONDITIONS[:3] == ("none", "M1-r", "route")
