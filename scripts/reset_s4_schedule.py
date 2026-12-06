#!/usr/bin/env python3
"""Create deterministic ReSet-dev schedules and twin plan placeholders."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from seahaze.reset.construction import build_item_plans


def run(args) -> int:
    base_ids = [line.strip() for line in args.base_ids.read_text(encoding="utf-8").splitlines() if line.strip()]
    primary, twins = build_item_plans(base_ids, seed=args.seed, twin_fraction=args.twin_fraction)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, rows in (("s4_primary_schedule_private.jsonl", primary), ("s4_twin_schedule_private.jsonl", twins)):
        path = args.out / name
        with path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(asdict(row), ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "base_dialogues": len(base_ids),
        "primary_items": len(primary),
        "twins": len(twins),
        "r_counts": {str(value): sum(item.r_count == value for item in primary) for value in (1, 4, 8)},
        "seed": args.seed,
        "twin_fraction": args.twin_fraction,
    }
    (args.out / "s4_schedule_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--twin-fraction", type=float, default=0.3)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
