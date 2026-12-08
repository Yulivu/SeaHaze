#!/usr/bin/env python3
"""Run ReSet behavior conditions with one local vLLM model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider, expand_behavior_jobs, result_row


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    jobs = expand_behavior_jobs(items, tuple(args.conditions))
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            chat_template_kwargs={"enable_thinking": False} if args.disable_thinking else None,
        )
    )
    results = provider.generate(jobs, max_new_tokens=args.max_new_tokens)
    rows = [result_row(job, result) for job, result in zip(jobs, results, strict=True)]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "behavior_rows_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "model": str(args.model),
        "items": len(items),
        "jobs": len(rows),
        "status_counts": {},
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
    }
    for row in rows:
        summary["status_counts"][row["status"]] = summary["status_counts"].get(row["status"], 0) + 1
    (args.out / "behavior_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--conditions", nargs="+", choices=("none", "latest"), default=("none", "latest"))
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
