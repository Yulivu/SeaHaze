from __future__ import annotations

from scripts.s26_newdata import TYPES, _phrase_ok


def test_newdata_has_six_target_types():
    assert len(TYPES) == 6
    assert len({row[0] for row in TYPES}) == 6


def test_phrase_check_rejects_duplicates_and_original_collisions():
    messages = [{"role": "user", "content": "Blue marbles rolling."}]
    assert not _phrase_ok(messages, ["Blue marbles rolling"])
    assert not _phrase_ok([], ["same", "same"])
    assert _phrase_ok(messages, ["Fresh ink drying", "Candles in jars"])
