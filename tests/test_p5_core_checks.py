import argparse
import json

from scripts.reset_p5_core_checks_report import run
from scripts.reset_s4_judges import _apply_threshold, _candidate_item


def test_p5_judge_candidate_switch_includes_explicit_and_twins() -> None:
    item = {
        "operation": "revise",
        "ambiguity": "L0",
        "twin_of": "parent",
    }
    assert _candidate_item(item) is False
    assert _candidate_item(item, include_all_generated=True) is True


def test_p5_judge_threshold_is_applied() -> None:
    rows = [{"score": -1.5}, {"score": -2.5}]
    assert _apply_threshold(rows, -2.0) == [
        {"score": -1.5, "label": "yes"},
        {"score": -2.5, "label": "no"},
    ]


def test_core_report_keeps_raw_composition_and_filters_design_invalid(tmp_path) -> None:
    items = [
        {"item_id": "t1", "reset_type": "T1", "operation": "keep"},
        {"item_id": "t2", "reset_type": "T2", "operation": "control"},
        {"item_id": "t7", "reset_type": "T7", "operation": "revoke"},
        {"item_id": "t8m", "reset_type": "T8", "operation": "mention"},
    ]
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n",
        encoding="utf-8",
    )
    base_path = tmp_path / "base.json"
    cells = {
        f"{item['reset_type']}:{item['operation']}": {
            "n": 1,
            "old_behavior_rate": 0.0,
            "retained": True,
        }
        for item in items
    }
    base_path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    for judge in ("qwen", "gemma"):
        path = tmp_path / judge
        path.mkdir()
        (path / "judge_rows_private.jsonl").write_text(
            json.dumps({"item_id": "t8m", "label": "no"}) + "\n",
            encoding="utf-8",
        )
    args = argparse.Namespace(
        items=items_path,
        base_metrics=base_path,
        judge=[("qwen", tmp_path / "qwen"), ("gemma", tmp_path / "gemma")],
        include_all_generated=True,
        out=tmp_path / "out",
    )
    assert run(args) == 0
    report = json.loads((tmp_path / "out" / "p5_core_checks.json").read_text())
    assert report["raw_core_items"] == 4
    assert report["design_valid_items"] == 2
    assert report["raw_passed_items"] == 4
    assert report["design_invalid_passed_items"] == 2
    assert report["passed_items"] == 2
