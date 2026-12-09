import argparse
import json

from scripts.reset_p5_design_filter import run


def test_design_filter_writes_valid_and_invalid(tmp_path) -> None:
    items = tmp_path / "items.jsonl"
    items.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "item_id": "keep",
                        "base_id": "b",
                        "history_id": "h",
                        "reset_type": "T7",
                        "operation": "keep",
                    }
                ),
                json.dumps(
                    {
                        "item_id": "revoke",
                        "base_id": "b",
                        "history_id": "h",
                        "reset_type": "T7",
                        "operation": "revoke",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    args = argparse.Namespace(items=items, out=tmp_path / "out")
    assert run(args) == 0
    report = json.loads((tmp_path / "out" / "design_filter_metrics.json").read_text())
    assert report["valid_items"] == 1
    assert report["invalid_items"] == 1
