#!/usr/bin/env python3
"""Build typed ReSet probe items from selected dev dialogues."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from seahaze.data import _pippa_turns
from seahaze.prompts import pippa_persona
from seahaze.reset.items import build_probe_items
from seahaze.reset.phrases import load_phrase_table

TARGET_TOKENS = {"8K": 8_000, "16K": 16_000, "32K": 32_000}


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rendered_count(tokenizer, messages):
    text = s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        preserve_thinking=False,
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _truncate(tokenizer, messages, target):
    output = [dict(message) for message in messages]
    while len(output) > 2 and _rendered_count(tokenizer, output) > target:
        output.pop(1)
    return output


def run(args) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    table = load_phrase_table(args.table)
    type_weights = None
    if args.weights_json:
        type_weights = json.loads(args.weights_json.read_text(encoding="utf-8")).get("type_weights")
    rows = _read_jsonl(args.dev)
    items = []
    for index, row in enumerate(rows, start=1):
        record = row["record_private"]
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        messages = [{"role": "system", "content": persona}]
        messages.extend(turn.as_chat() for turn in _pippa_turns(record))
        target = TARGET_TOKENS[row["length_bucket"]]
        messages = _truncate(tokenizer, messages, target)
        items.extend(
            build_probe_items(
                base_id=row["base_id"],
                messages=messages,
                history_tokens=target,
                phrase_table=table,
                seed=args.seed,
                twin_fraction=args.twin_fraction,
                type_weights=type_weights,
            )
        )
        if index % args.progress_every == 0 or index == len(rows):
            print(json.dumps({"phase": "reset_s4_build_items", "done": index, "total": len(rows)}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "reset_items_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "dialogue_records": len(rows),
        "items": len(items),
        "twins": sum(bool(item.get("twin_of")) for item in items),
        "by_type": dict(Counter(item["reset_type"] for item in items)),
        "by_operation": dict(Counter(item["operation"] for item in items)),
        "by_ambiguity": dict(Counter(item["ambiguity"] for item in items)),
        "by_r": dict(Counter(str(item["r_count"]) for item in items)),
        "generation_needed": sum(bool(item.get("generation", {}).get("needed")) for item in items),
    }
    (args.out / "s4_item_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--twin-fraction", type=float, default=0.3)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--weights-json", type=Path)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
