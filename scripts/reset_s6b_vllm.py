#!/usr/bin/env python3
"""Run ReSet S6b vLLM conditions: none, latest, and ledger."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.conditions import explicit_messages
from seahaze.reset.ledger import build_ledgers_batched, ledger_messages
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider, result_row


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _base_row(item: dict, condition: str, messages: list[dict[str, str]]) -> dict:
    return {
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
        "condition": condition,
        "messages": messages,
    }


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
            max_num_seqs=args.max_num_seqs,
            chat_template_kwargs={"enable_thinking": False} if args.disable_thinking else None,
        )
    )
    jobs = []
    ledger_metadata = {}
    ledger_results = {}
    if "ledger" in args.conditions:
        ledger_results = build_ledgers_batched(
            provider,
            {
                item["item_id"]: item["messages"][:-1]
                for item in items
            },
        )
    for item in items:
        for condition in args.conditions:
            if condition == "none":
                messages = [dict(message) for message in item["messages"]]
            elif condition == "latest":
                from seahaze.reset.api import add_latest_instruction

                messages = add_latest_instruction(item["messages"])
            elif condition == "ledger":
                result = ledger_results[item["item_id"]]
                messages = ledger_messages(item["messages"], result["ledger"])
                ledger_metadata[item["item_id"]] = {
                    "ledger_entries": len(result["ledger"]),
                    "ledger_calls": result["calls"],
                    "ledger_input_tokens": result["input_tokens"],
                    "ledger_output_tokens": result["output_tokens"],
                    "ledger_failures": result["failures"],
                }
            elif condition == "explicit":
                if item["operation"] not in {"revoke", "revise"}:
                    continue
                messages = explicit_messages(item)
            else:
                raise ValueError(f"unsupported vLLM condition: {condition}")
            jobs.append(_base_row(item, condition, messages))
    results = provider.generate(jobs, max_new_tokens=args.max_new_tokens)
    rows = [result_row(job, result) for job, result in zip(jobs, results, strict=True)]
    for row in rows:
        if row["condition"] == "ledger":
            row.update(ledger_metadata[row["item_id"]])
    if "explicit" in args.conditions:
        if args.none_rows is None:
            raise ValueError("--none-rows is required when explicit copies non-applicable items")
        none_by_id = {
            row["item_id"]: row
            for row in _read_jsonl(args.none_rows)
            if row.get("condition") == "none"
        }
        for item in items:
            if item["operation"] in {"revoke", "revise"}:
                continue
            source = none_by_id.get(item["item_id"])
            if source is None:
                raise ValueError(f"missing source none row for {item['item_id']}")
            rows.append(
                {
                    **source,
                    "condition": "explicit",
                    "copied_from": "none_s5_different_run",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "behavior_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    status_counts = {}
    for row in rows:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    summary = {
        "items": len(items),
        "jobs": len(rows),
        "generated_jobs": len(jobs),
        "copied_jobs": len(rows) - len(jobs),
        "conditions": list(args.conditions),
        "status_counts": status_counts,
        "ledger": {
            "items": len(ledger_metadata),
            "calls": sum(value["ledger_calls"] for value in ledger_metadata.values()),
            "input_tokens": sum(value["ledger_input_tokens"] for value in ledger_metadata.values()),
            "output_tokens": sum(value["ledger_output_tokens"] for value in ledger_metadata.values()),
            "failures": sum(value["ledger_failures"] for value in ledger_metadata.values()),
        },
    }
    (args.out / "behavior_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--none-rows", type=Path)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("none", "latest", "explicit", "ledger"),
        required=True,
    )
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
