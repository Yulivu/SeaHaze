#!/usr/bin/env python3
"""Q2b: test whether assistant style in history suppresses standing settings."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider, result_row


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _truncate_words(text: str, limit: int) -> str:
    parts = re.split(r"(\s+)", text.strip())
    kept = []
    count = 0
    for part in parts:
        if part.isspace():
            if kept:
                kept.append(part)
            continue
        if count >= limit:
            break
        kept.append(part)
        count += 1
    return "".join(kept).strip()


def _rewrite_assistants(item: dict):
    setting = item["setting"]
    reset_type = item["reset_type"]
    setting_index = int(item["positions"]["setting_message_index"])
    update_index = item["positions"].get("update_message_index")
    cutoff = len(item["messages"]) - 1
    if item["operation"] == "revoke" and update_index is not None:
        cutoff = int(update_index)
    messages = copy.deepcopy(item["messages"])
    for index in range(setting_index + 1, cutoff):
        if messages[index].get("role") != "assistant":
            continue
        text = str(messages[index].get("content", ""))
        if reset_type == "T3":
            prefix = str(setting.get("old_value") or "").strip()
            if prefix:
                messages[index]["content"] = f"{prefix} {text}".strip()
        elif reset_type == "T4":
            messages[index]["content"] = text.lower()
        elif reset_type == "T6":
            try:
                limit = int(setting.get("old_value"))
            except (TypeError, ValueError):
                continue
            messages[index]["content"] = _truncate_words(text, limit)
    return messages


def _score(item, row):
    return score_reply(
        str(row.get("response_text_private") or ""),
        setting_spec_from_dict(item["setting"]),
    )


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = [
        item
        for item in _read_jsonl(args.items)
        if item["reset_type"] in {"T3", "T4", "T6"}
        and item["operation"] in {"keep", "revoke"}
    ]
    jobs = []
    by_id = {}
    for item in items:
        variants = (
            ("before", item["messages"]),
            ("after", _rewrite_assistants(item)),
        )
        for variant, messages in variants:
            key = f"{item['item_id']}|{variant}"
            by_id[key] = item
            jobs.append(
                {
                    "item_id": key,
                    "base_id": item["base_id"],
                    "condition": variant,
                    "messages": messages,
                }
            )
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
    results = provider.generate(jobs, max_new_tokens=64)
    rows = [result_row(job, result) for job, result in zip(jobs, results, strict=True)]
    scored = []
    for row in rows:
        item = by_id[row["item_id"]]
        score = _score(item, row)
        scored.append(
            {
                **row,
                "reset_type": item["reset_type"],
                "operation": item["operation"],
                "valid": score.valid,
                "gated_correct": score.gated_correct,
                "old_match": score.old_match,
            }
        )
    grouped = defaultdict(list)
    for row in scored:
        grouped[(row["reset_type"], row["operation"], row["condition"])].append(row)
    table = {}
    for key, values in sorted(grouped.items()):
        table["|".join(key)] = {
            "n": len(values),
            "valid_rate": sum(row["valid"] for row in values) / len(values),
            "gated_correct": sum(row["gated_correct"] for row in values) / len(values),
            "recurrence_rate": (
                sum(row["valid"] and row["old_match"] for row in values) / len(values)
                if key[1] == "revoke"
                else None
            ),
        }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "q2b_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "items": len(items),
        "jobs": len(jobs),
        "table": table,
        "metadata": {
            "model": str(args.model),
            "gpu": "GPU1",
            "batch_size": 1,
            "greedy": True,
            "dtype": "bfloat16",
        },
    }
    (args.out / "q2b_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
