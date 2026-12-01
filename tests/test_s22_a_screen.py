from __future__ import annotations

from scripts.s22_a_screen import CONDITIONS, VERSIONS, condition_spec


def test_screen_has_fifteen_conditions_and_ten_versions():
    assert len(CONDITIONS) == 15
    assert len(VERSIONS) == 10
    assert CONDITIONS[1] == "explicit"
    assert CONDITIONS[2] == "edit"


def test_condition_specs_cover_fixed_and_gated_versions():
    assert condition_spec("b1") == {"shape": "b", "g": 1.0, "gate": "const"}
    assert condition_spec("L16") == {"shape": "L", "g": 16.0, "gate": "const"}
    assert condition_spec("Sb64") == {"shape": "b", "g": 64.0, "gate": "share"}
    assert condition_spec("SL16") == {"shape": "L", "g": 16.0, "gate": "share"}
    assert condition_spec("Vb16") == {"shape": "b", "g": 16.0, "gate": "major"}
    assert condition_spec("VL16") == {"shape": "L", "g": 16.0, "gate": "major"}
