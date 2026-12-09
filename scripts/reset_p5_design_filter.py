#!/usr/bin/env python3
"""Split P5 items into design-valid and design-invalid sets."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.design import is_valid_type_operation


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    valid = [
        item
        for item in items
        if is_valid_type_operation(str(item["reset_type"]), str(item["operation"]))
    ]
    invalid = [
        item
        for item in items
        if not is_valid_type_operation(str(item["reset_type"]), str(item["operation"]))
    ]
    _write_jsonl(args.out / "items_design_valid_private.jsonl", valid)
    _write_jsonl(args.out / "items_design_invalid_private.jsonl", invalid)
    report = {
        "input_items": len(items),
        "valid_items": len(valid),
        "invalid_items": len(invalid),
        "valid_by_cell": dict(
            sorted(Counter(f"{item['reset_type']}:{item['operation']}" for item in valid).items())
        ),
        "invalid_by_cell": dict(
            sorted(Counter(f"{item['reset_type']}:{item['operation']}" for item in invalid).items())
        ),
        "valid_base_dialogues": len({str(item["base_id"]) for item in valid}),
        "valid_histories": len(
            {
                str(item.get("history_id", item["item_id"]))
                for item in valid
            }
        ),
    }
    (args.out / "design_filter_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
