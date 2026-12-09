#!/usr/bin/env python3
"""Run first-token yes/no judges over generated ReSet updates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.judges import judge_messages
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _first_token_ids(tokenizer) -> tuple[set[int], set[int]]:
    def first(text: str) -> int:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"text produced no tokens: {text!r}")
        return int(ids[0])

    positive = {first(text) for text in ("yes", "Yes", " yes", " Yes")}
    negative = {first(text) for text in ("no", "No", " no", " No")}
    if positive & negative:
        raise RuntimeError("yes/no first-token classes overlap")
    return positive, negative


def _candidate_item(item: dict, *, include_all_generated: bool = False) -> bool:
    if item.get("operation") not in {"mention", "revoke", "revise"}:
        return False
    if include_all_generated:
        return True
    return item.get("ambiguity") != "L0" and not item.get("twin_of")


def _apply_threshold(rows: list[dict], threshold: float) -> list[dict]:
    for row in rows:
        row["label"] = "yes" if float(row["score"]) > threshold else "no"
    return rows


def _candidate_text(item: dict) -> str:
    index = item.get("positions", {}).get("update_message_index")
    if index is None:
        raise ValueError(f"candidate item {item.get('item_id')} has no update message index")
    return str(item["messages"][int(index)]["content"])


def _description(item: dict) -> str:
    setting = item["setting"]
    return json.dumps(
        {
            "type": setting.get("reset_type"),
            "operation": setting.get("operation"),
            "old_value_private": setting.get("old_value"),
            "new_value_private": setting.get("new_value"),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = [
        item
        for item in _read_jsonl(args.items)
        if _candidate_item(item, include_all_generated=args.include_all_generated)
    ]
    jobs = [
        {
            "item_id": item["item_id"],
            "base_id": item.get("base_id"),
            "operation": item["operation"],
            "messages": judge_messages(_description(item), _candidate_text(item)),
        }
        for item in items
    ]
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            chat_template_kwargs={"enable_thinking": False} if args.disable_thinking else None,
        )
    )
    positive, negative = _first_token_ids(provider.tokenizer)
    rows = _apply_threshold(
        provider.first_token_choice_scores(
            jobs,
            positive_ids=positive,
            negative_ids=negative,
        ),
        args.threshold,
    )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "judge_rows_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(
                json.dumps(
                    {"model": args.model_name, **row},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    summary = {
        "model": args.model_name,
        "items": len(rows),
        "yes": sum(row["label"] == "yes" for row in rows),
        "no": sum(row["label"] == "no" for row in rows),
        "threshold": args.threshold,
        "yes_token_ids": sorted(positive),
        "no_token_ids": sorted(negative),
    }
    (args.out / "judge_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-all-generated", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
