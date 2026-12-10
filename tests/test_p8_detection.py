from scripts.reset_p8_detection import _parse_a1, _parse_a2


def test_parse_a1_pairs_and_failures() -> None:
    pairs, ok = _parse_a1("设定=4; 被改=7\n设定=9; 被改=none")
    assert ok is True
    assert pairs == {(4, 7)}
    assert _parse_a1("bad output") == (set(), False)


def test_parse_a2_number_or_none() -> None:
    assert _parse_a2("U12") == (12, True)
    assert _parse_a2("[U3]") == (3, True)
    assert _parse_a2("none") == (None, True)
    assert _parse_a2("I cannot answer") == (None, False)
    assert _parse_a2("") == (None, False)
