from scripts.reset_p8_behavior_report import _fmt, _interval, _markdown


def test_p8_behavior_formatting() -> None:
    assert _fmt(None) == "NA"
    assert _fmt(0.5) == "0.5000"
    assert _interval(None) == "NA"
    assert _interval({"mean": 0.1, "ci_low": 0.0, "ci_high": 0.2}) == (
        "0.1000 [0.0000, 0.2000]"
    )


def test_p8_behavior_markdown_skips_empty_subsets() -> None:
    report = {
        "items": 1,
        "conditions": ["none"],
        "pairs": [],
        "models": {
            "m": {
                "complete_items": 1,
                "tables": {
                    "all": {
                        "none": {
                            "n": 1,
                            "target_score": 1.0,
                            "lva": 1.0,
                            "recurrence_rate": 0.0,
                            "keep_rate": None,
                            "false_revoke_rate": None,
                            "cross_use_rate": 0.0,
                            "composite_score": None,
                            "invalid_rate": 0.0,
                        }
                    },
                    "r1": {},
                },
                "paired": {"all": {}, "measurable_v2": {}},
            }
        },
    }
    assert "r1" not in _markdown(report)
