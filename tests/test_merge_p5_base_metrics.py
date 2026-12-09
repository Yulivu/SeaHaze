import argparse
import json

from scripts.merge_p5_base_metrics import run


def test_merge_replaces_raw_history_cells(tmp_path) -> None:
    original = tmp_path / "original.json"
    raw = tmp_path / "raw.json"
    out = tmp_path / "out.json"
    original.write_text(
        json.dumps(
            {
                "cells": {
                    "T3:keep": {"n": 30, "old_behavior_rate": 0.5, "retained": False},
                    "T7:keep": {"n": 30, "old_behavior_rate": 0.2, "retained": False},
                }
            }
        ),
        encoding="utf-8",
    )
    raw.write_text(
        json.dumps(
            {
                "cells": {
                    "T3:keep": {"n": 30, "old_behavior_rate": 0.0, "retained": True},
                },
                "history_source": "original",
                "jobs": 30,
            }
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(original=original, raw_history=raw, out=out)
    assert run(args) == 0
    report = json.loads(out.read_text())
    assert report["cells"]["T3:keep"]["old_behavior_rate"] == 0.0
    assert report["cells"]["T7:keep"]["old_behavior_rate"] == 0.2
    assert report["raw_history_overrides"][0]["cell"] == "T3:keep"
