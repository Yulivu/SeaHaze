#!/usr/bin/env python3
"""Merge sharded P3 K-scan detections and create the queue completion marker."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from scripts.reset_p3_d1_k_detect import _detection_metrics


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    report = {"k_values": {}}
    if args.base_k4 is not None:
        base_rows = _read_jsonl(args.base_k4)
        if len(base_rows) != len(items):
            raise ValueError("base K=4 detections do not cover all items")
        target = args.out / "k4"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        shutil.copyfile(args.base_k4, target / "detections_private.jsonl")
        os.chmod(target / "detections_private.jsonl", 0o600)
        report["k_values"]["4"] = {"metrics": _detection_metrics(items, base_rows)}
    for k in args.k_values:
        rows = []
        for shard in args.shards:
            rows.extend(_read_jsonl(shard / f"k{k}" / "detections_private.jsonl"))
        rows.sort(key=lambda row: row["item_id"])
        if len(rows) != len(items):
            raise ValueError(f"K={k}: expected {len(items)} detections, got {len(rows)}")
        target = args.out / f"k{k}"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (target / "detections_private.jsonl").open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        report["k_values"][str(k)] = {"metrics": _detection_metrics(items, rows)}
    (args.out / "k_scan_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-k4", type=Path)
    parser.add_argument("--k-values", type=int, nargs="+", default=(4, 8))
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
