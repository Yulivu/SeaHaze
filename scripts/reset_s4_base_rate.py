#!/usr/bin/env python3
"""Run no-setting probe baselines and flag cells above 10 percent."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from seahaze.reset.baseline import build_base_rate_jobs, score_base_rate
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    jobs = build_base_rate_jobs(items, per_cell=args.per_cell, seed=args.seed)
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            chat_template_kwargs={"enable_thinking": False} if args.disable_thinking else None,
        )
    )
    results = provider.generate(jobs, max_new_tokens=64)
    responses = []
    for job, result in zip(jobs, results, strict=True):
        responses.append(
            {
                "item_id": job["item_id"],
                "response_text_private": result.text,
                "status": "ok",
            }
        )
    scored = score_base_rate(jobs, responses)
    grouped = defaultdict(list)
    for row in scored:
        grouped[(row["reset_type"], row["operation"])].append(row)
    cells = {}
    for (reset_type, operation), selected in sorted(grouped.items()):
        rate = sum(row["old_match_valid"] for row in selected) / len(selected)
        cells[f"{reset_type}:{operation}"] = {
            "n": len(selected),
            "old_behavior_rate": rate,
            "retained": rate <= args.maximum_rate,
        }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    summary = {"cells": cells, "maximum_rate": args.maximum_rate, "jobs": len(jobs)}
    (args.out / "s4_base_rate_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(cells), "flagged": sum(not cell["retained"] for cell in cells.values())}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-cell", type=int, default=30)
    parser.add_argument("--maximum-rate", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
