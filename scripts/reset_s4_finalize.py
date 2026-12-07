#!/usr/bin/env python3
"""Apply the S4 base-rate screen and build the deterministic demo subset."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.baseline import apply_base_rate_screen
from seahaze.reset.gates import s4_gate
from seahaze.reset.sampling import select_demo


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run(args) -> int:
    items = _read_jsonl(args.items)
    metrics = json.loads(args.base_rate_metrics.read_text(encoding="utf-8"))
    retained, removed = apply_base_rate_screen(items, metrics)
    demo = select_demo(retained, total=args.demo_size, seed=args.seed)
    gate = s4_gate(retained, demo)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(args.out / "reset_items_retained_private.jsonl", retained)
    _write_jsonl(args.out / "reset_demo_private.jsonl", demo)
    summary = {
        "input_items": len(items),
        "retained_items": len(retained),
        "removed_items": len(items) - len(retained),
        "removed_by_cell": removed,
        "demo_items": len(demo),
        "demo_by_cell": {
            f"{key[0]}:{key[1]}": count
            for key, count in sorted(
                Counter((row["reset_type"], row["operation"]) for row in demo).items()
            )
        },
        "gate": gate,
    }
    (args.out / "s4_finalize_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "demo_by_cell"}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--base-rate-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demo-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
