from scripts.reset_p8_behavior_report import _fmt, _interval


def test_p8_behavior_formatting() -> None:
    assert _fmt(None) == "NA"
    assert _fmt(0.5) == "0.5000"
    assert _interval(None) == "NA"
    assert _interval({"mean": 0.1, "ci_low": 0.0, "ci_high": 0.2}) == (
        "0.1000 [0.0000, 0.2000]"
    )
