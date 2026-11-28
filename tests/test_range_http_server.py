from __future__ import annotations

from scripts import range_http_server


def test_range_regex_accepts_open_and_closed_ranges():
    assert range_http_server.RANGE_RE.fullmatch("bytes=0-15").groups() == ("0", "15")
    assert range_http_server.RANGE_RE.fullmatch("bytes=16-").groups() == ("16", "")
    assert range_http_server.RANGE_RE.fullmatch("bytes=0-1,4-5") is None
