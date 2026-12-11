#!/usr/bin/env python3
"""Make four fresh ID-only splits from the authorized public PIPPA source."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from seahaze.constants import MINORS_PATTERN
from seahaze.data import _pippa_turns
from seahaze.prompts import pippa_persona
from seahaze.reset.dialogues import ADULT_RE, dialogue_eligible, median_length, non_ascii_ratio
from seahaze.reset.fresh_split import split_ids, write_id_splits


def eligible(record, tokenizer):
    turns = _pippa_turns(record)
    if len(turns) < 30:
        return False
    text = "\n".join(turn.content for turn in turns)
    persona = pippa_persona(str(record.get("bot_name", "Assistant")),
                            str(record.get("bot_description", "")),
                            str(record.get("bot_definitions", "")))
    categories = f"{record.get('categories', '')}\n{text}\n{persona}"
    values = {"message_count": len(turns), "non_ascii_fraction": non_ascii_ratio(text),
              "assistant_median": median_length(t.content for t in turns if t.role == "assistant"),
              "user_median": median_length(t.content for t in turns if t.role == "user"),
              "minors": re.search(MINORS_PATTERN, categories) is not None,
              "adult": ADULT_RE.search(categories) is not None}
    if not dialogue_eligible(rendered_tokens=3000, **values):
        return False
    messages = [{"role": "system", "content": persona}, *[t.as_chat() for t in turns],
                {"role": "user", "content": "I'm back."}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False, preserve_thinking=False)
    tokens = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    return dialogue_eligible(rendered_tokens=tokens, **values)


def scan(path, tokenizer):
    digest = hashlib.sha256()
    ids = []
    count = 0
    with path.open("rb") as handle:
        for index, line in enumerate(handle):
            digest.update(line)
            if not line.strip():
                raise ValueError("PIPPA source contains a blank record")
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("PIPPA source contains a non-object record")
            if eligible(record, tokenizer):
                ids.append(f"pippa|{index:06d}")
            count += 1
    return ids, count, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--dev3-ids", type=int, required=True)
    parser.add_argument("--demo-ids", type=int, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    if args.source.name != "pippa_deduped.jsonl" or any(
        "seal" in part.lower() or "reserv" in part.lower() for part in args.source.resolve().parts
    ):
        raise ValueError("source must be the public PIPPA source, not a prior split")
    if args.out.exists():
        raise FileExistsError("output already exists")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    ids, rows, source_digest = scan(args.source, tokenizer)
    splits = split_ids(ids, seed=args.seed, dev3=args.dev3_ids, demo=args.demo_ids)
    provenance = {"source_sha256": source_digest, "source_rows": rows, "eligible": len(ids),
                  "tokenizer_revision": args.tokenizer.name, "code_commit": args.code_commit,
                  "policy": "s4-dialogue-eligibility-30-3000-32000-v1"}
    write_id_splits(args.out, splits, seed=args.seed, provenance=provenance)
    print(json.dumps({"source_rows": rows, "eligible": len(ids),
                      "counts": {name: len(values) for name, values in splits.items()}}), flush=True)


if __name__ == "__main__":
    main()
