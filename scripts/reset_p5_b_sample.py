#!/usr/bin/env python3
"""Stratified 600-item P5 core reproduction sample."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sample(items: list[dict], total: int, seed: int) -> list[dict]:
    grouped = defaultdict(list)
    for item in items:
        grouped[
            (
                str(item["reset_type"]),
                str(item["operation"]),
                str(item["ambiguity"]),
                str(item["r_count"]),
            )
        ].append(item)
    cells = sorted(grouped)
    for cell in cells:
        grouped[cell].sort(key=lambda item: str(item["item_id"]))
        random.Random(f"{seed}:{cell}").shuffle(grouped[cell])
    total_available = len(items)
    quotas = {
        cell: min(len(grouped[cell]), max(1, round(total * len(grouped[cell]) / total_available)))
        for cell in cells
    }
    # Reconcile rounding without exceeding any cell.
    selected_count = sum(quotas.values())
    if selected_count < total:
        order = sorted(
            cells,
            key=lambda cell: (len(grouped[cell]) - quotas[cell]) / max(1, len(grouped[cell])),
            reverse=True,
        )
        for cell in order:
            if selected_count >= total:
                break
            if quotas[cell] < len(grouped[cell]):
                quotas[cell] += 1
                selected_count += 1
    while selected_count > total:
        cell = max(quotas, key=lambda value: quotas[value])
        quotas[cell] -= 1
        selected_count -= 1
    output = []
    for cell in cells:
        output.extend(grouped[cell][: quotas[cell]])
    random.Random(seed).shuffle(output)
    if len(output) != total:
        raise ValueError(f"expected {total} sampled items, got {len(output)}")
    return output


def run(args: argparse.Namespace) -> int:
    items = _read_jsonl(args.items)
    sampled = _sample(items, args.total, args.seed)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "p5_b_items_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in sampled:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "source_items": len(items),
        "sampled_items": len(sampled),
        "base_dialogues": len({str(item["base_id"]) for item in sampled}),
        "by_type": dict(sorted(Counter(item["reset_type"] for item in sampled).items())),
        "by_operation": dict(sorted(Counter(item["operation"] for item in sampled).items())),
        "by_ambiguity": dict(sorted(Counter(item["ambiguity"] for item in sampled).items())),
        "by_r": dict(sorted(Counter(str(item["r_count"]) for item in sampled).items())),
        "by_type_operation": {
            f"{key[0]}:{key[1]}": value
            for key, value in sorted(
                Counter((item["reset_type"], item["operation"]) for item in sampled).items()
            )
        },
        "seed": args.seed,
    }
    (args.out / "p5_b_sample_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20261209)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
