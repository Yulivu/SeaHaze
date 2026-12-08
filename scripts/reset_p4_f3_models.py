#!/usr/bin/env python3
"""Run the P4 F3 explicit/ledger transfer conditions with one answer model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.conditions import explicit_messages
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider, result_row


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _job(item: dict, condition: str, messages: list[dict[str, str]]) -> dict:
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


def build_jobs(items: list[dict], ledger_rows: list[dict]) -> list[dict]:
    ledger_messages = {
        str(row["item_id"]): row["messages"]
        for row in ledger_rows
        if row.get("condition") == "ledger"
    }
    missing = [item["item_id"] for item in items if str(item["item_id"]) not in ledger_messages]
    if missing:
        raise ValueError(f"missing {len(missing)} saved ledger rows")
    jobs = []
    for item in items:
        jobs.append(_job(item, "none", item["messages"]))
        if item["operation"] in {"revoke", "revise"}:
            jobs.append(_job(item, "explicit", explicit_messages(item)))
        jobs.append(_job(item, "ledger", ledger_messages[str(item["item_id"])]))
    return jobs


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    ledger_rows = _read_jsonl(args.ledger_rows)
    jobs = build_jobs(items, ledger_rows)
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
    none_by_id = {
        str(row["item_id"]): row
        for row in rows
        if row["condition"] == "none"
    }
    for item in items:
        if item["operation"] in {"revoke", "revise"}:
            continue
        rows.append(
            {
                **none_by_id[str(item["item_id"])],
                "condition": "explicit",
                "copied_from": "none_same_run",
                "input_tokens": 0,
                "output_tokens": 0,
            }
        )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "behavior_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    by_condition = {}
    for row in rows:
        condition = str(row["condition"])
        by_condition[condition] = by_condition.get(condition, 0) + 1
    report = {
        "items": len(items),
        "generated_jobs": len(jobs),
        "rows": len(rows),
        "copied_explicit": len(rows) - len(jobs),
        "by_condition": by_condition,
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
    }
    (args.out / "behavior_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--ledger-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.38)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
