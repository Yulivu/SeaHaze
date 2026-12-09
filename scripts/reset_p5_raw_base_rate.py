#!/usr/bin/env python3
"""Rerun T3/T4/T6 base rates on original, unrewritten histories."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from seahaze.reset.baseline import build_base_rate_jobs, score_base_rate
from seahaze.reset.design import is_valid_type_operation
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _original_items(
    core_items: list[dict],
    generated_items: list[dict],
    selected_types: set[str],
) -> tuple[list[dict], dict]:
    generated = {str(item["item_id"]): item for item in generated_items}
    output = []
    missing = []
    for item in core_items:
        if item["reset_type"] not in selected_types:
            continue
        if not is_valid_type_operation(str(item["reset_type"]), str(item["operation"])):
            continue
        v1_id = str(item.get("v1_item_id", ""))
        source = generated.get(v1_id)
        if source is None:
            missing.append(v1_id)
            continue
        copied = dict(source)
        copied["core_item_id"] = str(item["item_id"])
        copied["reset_type"] = str(item["reset_type"])
        copied["operation"] = str(item["operation"])
        copied["history_id"] = str(item.get("history_id", source.get("history_id", v1_id)))
        copied["setting"] = dict(item["setting"])
        output.append(copied)
    if missing:
        raise ValueError(f"missing {len(missing)} original items")
    report = {
        "core_items": len(core_items),
        "selected_original_items": len(output),
        "selected_types": sorted(selected_types),
        "by_cell": dict(
            sorted(
                Counter(
                    f"{item['reset_type']}:{item['operation']}"
                    for item in output
                ).items()
            )
        ),
        "unique_histories_by_cell": {
            key: len({item["history_id"] for item in output if f"{item['reset_type']}:{item['operation']}" == key})
            for key in sorted({f"{item['reset_type']}:{item['operation']}" for item in output})
        },
    }
    return output, report


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    core_items = _read_jsonl(args.core_items)
    generated_items = _read_jsonl(args.original_items)
    originals, input_report = _original_items(core_items, generated_items, args.types)
    jobs = build_base_rate_jobs(
        originals,
        per_cell=args.per_cell,
        seed=args.seed,
        unique_histories=True,
    )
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
    responses = [
        {
            "item_id": job["item_id"],
            "response_text_private": result.text,
            "status": "ok",
        }
        for job, result in zip(jobs, results, strict=True)
    ]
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
    report = {
        "input": input_report,
        "jobs": len(jobs),
        "cells": cells,
        "maximum_rate": args.maximum_rate,
        "history_source": "original_v1_without_settings_or_v2_rewrites",
        "unique_histories_per_cell": True,
        "seed": args.seed,
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "p5_raw_base_rate_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"jobs": len(jobs), "cells": len(cells)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-items", type=Path, required=True)
    parser.add_argument("--original-items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--types", nargs="+", default=("T3", "T4", "T6"))
    parser.add_argument("--per-cell", type=int, default=30)
    parser.add_argument("--maximum-rate", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
