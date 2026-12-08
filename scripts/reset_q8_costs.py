#!/usr/bin/env python3
"""Aggregate P2 answer-time and offline-callable costs from saved rows."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_named(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def _answer_calls(row):
    if "answer_model_calls" in row:
        return int(row["answer_model_calls"])
    return 0 if row.get("copied_from") else 1


def summarize(items: list[dict], sources: list[tuple[str, Path]]) -> dict:
    by_item = {row["item_id"]: row for row in items}
    grouped = defaultdict(list)
    seen = set()
    for _source_name, path in sources:
        for row in _read_jsonl(path):
            key = (str(row["item_id"]), str(row["condition"]))
            if key in seen:
                continue
            seen.add(key)
            grouped[str(row["condition"])].append(row)
    output = {}
    for condition, rows in sorted(grouped.items()):
        values = defaultdict(list)
        for row in rows:
            item = by_item.get(row["item_id"], {})
            input_tokens = int(
                row.get("input_tokens")
                or item.get("history_tokens")
                or 0
            )
            output_tokens = int(
                row.get("output_tokens")
                or len(row.get("output_token_ids_private", []))
                or 0
            )
            values["answer_model_calls"].append(_answer_calls(row))
            values["prefill_tokens"].append(input_tokens)
            values["generated_tokens"].append(output_tokens)
            values["extra_forward_calls"].append(int(row.get("extra_forward_calls", 0)))
            values["offline_calls"].append(int(row.get("ledger_calls", 0)))
            values["offline_input_tokens"].append(int(row.get("ledger_input_tokens", 0)))
            values["offline_output_tokens"].append(int(row.get("ledger_output_tokens", 0)))
            if row.get("elapsed_seconds") is not None:
                values["answer_seconds"].append(float(row["elapsed_seconds"]))
        output[condition] = {
            "items": len(rows),
            "answer_model_calls": {
                "median": statistics.median(values["answer_model_calls"]),
                "total": sum(values["answer_model_calls"]),
            },
            "prefill_tokens": {
                "median": statistics.median(values["prefill_tokens"]),
                "total": sum(values["prefill_tokens"]),
            },
            "generated_tokens": {
                "median": statistics.median(values["generated_tokens"]),
                "total": sum(values["generated_tokens"]),
            },
            "extra_forward_calls": {
                "median": statistics.median(values["extra_forward_calls"]),
                "total": sum(values["extra_forward_calls"]),
            },
            "offline_calls": {
                "median": statistics.median(values["offline_calls"]),
                "total": sum(values["offline_calls"]),
            },
            "offline_input_tokens": sum(values["offline_input_tokens"]),
            "offline_output_tokens": sum(values["offline_output_tokens"]),
            "answer_seconds": (
                {
                    "median": statistics.median(values["answer_seconds"]),
                    "mean": statistics.fmean(values["answer_seconds"]),
                }
                if values["answer_seconds"]
                else None
            ),
        }
    return output


def run(args: argparse.Namespace) -> int:
    report = {
        "conditions": summarize(_read_jsonl(args.items), args.source),
        "v4_index": "NOT_RUN_INDEX_UNRELIABLE",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--source", action="append", type=_parse_named, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
