from scripts.reset_q7_plan import plan


def _diagnostics(none_score, given_score, invalid_rate):
    return {
        "s5": {
            "measurable_types": {
                "T1": {"measurable": True},
            }
        },
        "s6b": {
            "conditions": {
                "none": {
                    "cells": {
                        "T1|keep|L0": {
                            "n": 20,
                            "gated_score": none_score,
                            "invalid_rate": 0.0,
                        }
                    }
                },
                "v4-given": {
                    "cells": {
                        "T1|keep|L0": {
                            "n": 20,
                            "gated_score": given_score,
                            "invalid_rate": invalid_rate,
                        }
                    }
                },
            }
        },
    }


def test_q7_not_triggered_when_gain_and_invalidity_are_healthy():
    report = plan(_diagnostics(0.4, 0.6, 0.02))

    assert report["status"] == "NOT_TRIGGERED"
    assert report["types"]["T1"]["grids"] == []


def test_q7_triggered_by_small_gain_and_degeneration():
    report = plan(_diagnostics(0.4, 0.45, 0.11))

    assert report["status"] == "RUN_CONDITIONAL_GRIDS"
    assert report["types"]["T1"]["no_gain_grid"]
    assert report["types"]["T1"]["degeneration_grid"]
