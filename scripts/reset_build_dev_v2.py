#!/usr/bin/env python3
"""Build P3 dev-v2 while preserving dev-v1 unchanged."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.history_v2 import build_dev_v2


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    output, report = build_dev_v2(items)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "dev_v2_items_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in output:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    (args.out / "dev_v2_construction_metrics.json").write_text(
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

