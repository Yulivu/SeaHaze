#!/usr/bin/env python3
"""Select ReSet source dialogues and split dev/sealed sets."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts.s29_dataset import collect_used_indices
from seahaze.constants import MINORS_PATTERN
from seahaze.data import _pippa_turns
from seahaze.prompts import pippa_persona
from seahaze.reset.dialogues import ADULT_RE, dialogue_eligible, history_bucket, median_length, non_ascii_ratio
from seahaze.reset.sampling import split_dev_sealed


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                yield index, json.loads(line)


def _rendered_tokens(tokenizer, persona: str, turns) -> int:
    messages = [{"role": "system", "content": persona}]
    messages.extend(turn.as_chat() for turn in turns)
    messages.append({"role": "user", "content": "I'm back."})
    rendered = s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        preserve_thinking=False,
    )
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def run(args) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    excluded = collect_used_indices(args.exclude_root)
    eligible = []
    counters = Counter()
    for source_index, record in _iter_jsonl(args.pippa):
        counters["records"] += 1
        turns = _pippa_turns(dict(record))
        if len(turns) < args.minimum_messages:
            counters["short"] += 1
            continue
        text = "\n".join(turn.content for turn in turns)
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        categories = f"{record.get('categories', '')}\n{text}\n{persona}"
        minors = re.search(MINORS_PATTERN, categories) is not None
        adult = ADULT_RE.search(categories) is not None
        rendered = _rendered_tokens(tokenizer, persona, turns)
        stats = {
            "message_count": len(turns),
            "rendered_tokens": rendered,
            "non_ascii_fraction": non_ascii_ratio(text),
            "assistant_median": median_length(turn.content for turn in turns if turn.role == "assistant"),
            "user_median": median_length(turn.content for turn in turns if turn.role == "user"),
            "minors": minors,
            "adult": adult,
        }
        if not dialogue_eligible(
            message_count=stats["message_count"],
            rendered_tokens=stats["rendered_tokens"],
            non_ascii_fraction=stats["non_ascii_fraction"],
            assistant_median=stats["assistant_median"],
            user_median=stats["user_median"],
            minors=minors,
            adult=adult,
            minimum_messages=args.minimum_messages,
            minimum_tokens=args.minimum_tokens,
            maximum_tokens=args.maximum_tokens,
        ):
            counters["ineligible"] += 1
            continue
        counters["eligible"] += 1
        if source_index in excluded:
            counters["previously_used"] += 1
            continue
        counters["unused_eligible"] += 1
        eligible.append(
            {
                "source_index": source_index,
                "base_id": f"pippa|{source_index:06d}",
                "rendered_tokens": rendered,
                "length_bucket": history_bucket(rendered),
                "record_private": record,
            }
        )
    dev, sealed = split_dev_sealed(eligible, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    outputs = (
        ("eligible_private.jsonl", eligible),
        ("dev_private.jsonl", dev),
        ("sealed_private.jsonl", sealed),
    )
    for name, rows in outputs:
        path = args.out / name
        with path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "counters": dict(counters),
        "eligible_unused": len(eligible),
        "dev": len(dev),
        "sealed": len(sealed),
        "dev_length_buckets": dict(Counter(row["length_bucket"] for row in dev)),
        "sealed_length_buckets": dict(Counter(row["length_bucket"] for row in sealed)),
        "median_rendered_tokens": statistics.median(row["rendered_tokens"] for row in eligible) if eligible else None,
        "seed": args.seed,
        "excluded_source_indices": len(excluded),
    }
    (args.out / "s4_selection_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pippa", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-root", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--minimum-messages", type=int, default=30)
    parser.add_argument("--minimum-tokens", type=int, default=3_000)
    parser.add_argument("--maximum-tokens", type=int, default=32_000)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
