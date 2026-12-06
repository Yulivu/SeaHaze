#!/usr/bin/env python3
"""Run the ReSet ledger-auto condition with a local vLLM model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.ledger import build_ledger, ledger_messages
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider, result_row


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    )
    jobs = []
    ledger_metadata = []
    for item in items:
        history = item["messages"][:-1]
        ledger_result = build_ledger(provider, history)
        condition_messages = ledger_messages(item["messages"], ledger_result["ledger"])
        jobs.append(
            {
                **{
                    key: item.get(key)
                    for key in (
                        "item_id",
                        "base_id",
                        "reset_type",
                        "operation",
                        "ambiguity",
                        "r_count",
                        "history_tokens",
                    )
                },
                "condition": "ledger",
                "messages": condition_messages,
            }
        )
        ledger_metadata.append(
            {
                "item_id": item["item_id"],
                "ledger_entries": len(ledger_result["ledger"]),
                "ledger_calls": ledger_result["calls"],
                "ledger_input_tokens": ledger_result["input_tokens"],
                "ledger_output_tokens": ledger_result["output_tokens"],
            }
        )
    results = provider.generate(jobs, max_new_tokens=args.max_new_tokens)
    rows = [result_row(job, result) for job, result in zip(jobs, results, strict=True)]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "ledger_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "ledger_calls": sum(row["ledger_calls"] for row in ledger_metadata),
        "ledger_entries": sum(row["ledger_entries"] for row in ledger_metadata),
        "ledger_input_tokens": sum(row["ledger_input_tokens"] for row in ledger_metadata),
        "ledger_output_tokens": sum(row["ledger_output_tokens"] for row in ledger_metadata),
    }
    (args.out / "ledger_cost_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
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
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
