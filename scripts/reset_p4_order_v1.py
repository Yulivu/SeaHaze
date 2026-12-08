#!/usr/bin/env python3
"""Restore v1 items in the exact P4 v2 random order."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def order_v1(v2_items: list[dict], v1_items: list[dict]) -> list[dict]:
    by_id = {str(item["item_id"]): item for item in v1_items}
    output = []
    missing = []
    for v2 in v2_items:
        v1_id = v2.get("v1_item_id")
        if v1_id is None or str(v1_id) not in by_id:
            missing.append(str(v1_id))
            continue
        copied = dict(by_id[str(v1_id)])
        copied["v1_item_id"] = str(copied["item_id"])
        copied["version"] = "v1"
        output.append(copied)
    if missing:
        raise ValueError(f"missing {len(missing)} v1 items")
    return output


def run(args: argparse.Namespace) -> int:
    v2_items = _read_jsonl(args.v2_items)
    v1_items = _read_jsonl(args.v1_items)
    output = order_v1(v2_items, v1_items)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "items_ordered_v1_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in output:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "v2_items": len(v2_items),
        "v1_source_items": len(v1_items),
        "ordered_v1_items": len(output),
        "unique_v1_items": len({item["item_id"] for item in output}),
    }
    (args.out / "v1_order_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-items", type=Path, required=True)
    parser.add_argument("--v1-items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
