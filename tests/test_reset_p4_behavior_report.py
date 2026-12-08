from __future__ import annotations

from scripts.reset_p4_behavior_report import _markdown, _parse_comparison


def test_parse_comparison() -> None:
    assert _parse_comparison("latest:none") == ("latest", "none")


def test_markdown_uses_condition_overall() -> None:
    report = {
        "suite": "test",
        "models": {
            "qwen": {
                "conditions": {
                    "none": {
                        "overall": {
                            "n": 2,
                            "raw_score": 0.5,
                            "gated_score": 0.5,
                            "invalid_rate": 0.0,
                            "median_words": 4.0,
                        }
                    }
                },
                "paired": {},
            }
        },
    }
    assert "| none | 2 | 0.5000 |" in _markdown(report)
