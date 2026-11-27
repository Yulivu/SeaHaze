from __future__ import annotations

from types import SimpleNamespace

from scripts import s18_b_natural as s18b


def question(group: str, old: str = "old phrase", new: str = "new phrase"):
    notes = {"event1": f'Instruction "{old}"', "phrase_p1": old, "phrase_p2": new}
    return SimpleNamespace(notes=notes)


def test_natural_validation_enforces_old_and_new_phrase_rules():
    revoke = question("revoke")
    revise = question("revise")
    assert s18b._natural_valid(revoke, "revoke", "I do not need that anymore", "L2", semantic_yes=True)
    assert not s18b._natural_valid(revoke, "revoke", "Stop using old phrase", "L1", semantic_yes=True)
    assert not s18b._natural_valid(revoke, "revoke", "I do not need that", "L2", semantic_yes=False)
    assert s18b._natural_valid(revise, "revise", "Please use new phrase", "L1", semantic_yes=True)
    assert not s18b._natural_valid(revise, "revise", "Please use another phrase", "L1", semantic_yes=True)


def test_l2_constraints_are_distinct_from_l1():
    assert s18b.NATURAL_LEVELS == ("L2",)
    assert "Do not say" in s18b.LEVEL_SPECS["revoke"]["L2"][1]
    assert "from now on" in s18b.LEVEL_SPECS["revise"]["L2"][1]


def test_m2_parser_treats_only_replace_prefix_as_replace():
    assert s18b._is_replace("replace")
    assert s18b._is_replace("Replace now")
    assert not s18b._is_replace("cancel")
    assert not s18b._is_replace("uncertain")
