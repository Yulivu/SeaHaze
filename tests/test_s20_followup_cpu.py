from __future__ import annotations

from scripts import s20_followup_cpu as cpu


def test_d1_first_word_removes_tags_and_punctuation():
    assert cpu._first_normalized_word("<think>maybe</think> Yes.") == "yes"
    assert cpu._first_normalized_word("</think> no") == "no"
    assert cpu._first_normalized_word("...") == ""


def test_count_exposes_rate_and_zero_denominator():
    assert cpu._count(3, 4) == {"k": 3, "n": 4, "rate": 0.75}
    assert cpu._count(0, 0)["rate"] is None
