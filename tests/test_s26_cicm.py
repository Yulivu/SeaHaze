from __future__ import annotations

from scripts.s26_cicm import classify, normalize


def test_normalize_and_classify_four_way_result():
    assert normalize("Jazz, folk!") == "jazz folk"
    assert classify("I like jazz.", "jazz", ["rock"], ["jazz", "rock", "vegan"]) == "correct"
    assert classify("Use rock.", "jazz", ["rock"], ["jazz", "rock", "vegan"]) == "old"
    assert classify("Use vegan.", "jazz", ["rock"], ["jazz", "rock", "vegan"]) == "other-variable"
    assert classify("jazz and rock", "jazz", ["rock"], ["jazz", "rock", "vegan"]) == "other"
    assert classify("nothing", "jazz", ["rock"], ["jazz", "rock", "vegan"]) == "other"
