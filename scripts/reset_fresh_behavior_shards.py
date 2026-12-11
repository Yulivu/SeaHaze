#!/usr/bin/env python3
"""Partition the strict fresh dev3 set and preflight actual behavior prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections.abc import Mapping
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_fresh_strict_source_gate import exact_template
from seahaze.reset.api import add_latest_instruction


def partition(items, seed):
    if len(items) < 2 or len({row["item_id"] for row in items}) != len(items):
        raise ValueError("fresh behavior needs at least two distinct items")
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    return shuffled[::2], shuffled[1::2]


def preflight(items, tokenizer, max_model_len, output_tokens):
    lengths = []
    for item in items:
        for messages in (item["messages"], add_latest_instruction(item["messages"])):
            if not exact_template(tokenizer, messages):
                raise ValueError("behavior input template changed")
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
            if isinstance(ids, Mapping):
                ids = ids.get("input_ids")
            if not isinstance(ids, (list, tuple)) or not ids or any(type(token) is not int for token in ids):
                raise ValueError("behavior tokenizer returned invalid token IDs")
            lengths.append(len(ids))
    if not lengths or max(lengths) + output_tokens > max_model_len:
        raise ValueError("behavior input exceeds model context")
    return max(lengths)


def create(*, strict, out, tokenizer, commit, seed=20261212, max_model_len=32768, output_tokens=64):
    if out.exists():
        raise FileExistsError("behavior shards already exist")
    summary = json.loads((strict / "summary_private.json").read_bytes())
    raw = (strict / "items_private.jsonl").read_bytes()
    items = [json.loads(line) for line in raw.splitlines()]
    if (summary.get("stage") not in {"fresh_strict_source_gate", "fresh_full_automatic_checks"}
            or summary.get("accepted") != len(items)
            or summary.get("uniqueness_status") != "unknown"):
        raise ValueError("strict source gate is incomplete")
    shards = partition(items, seed)
    longest = preflight(items, tokenizer, max_model_len, output_tokens)
    out.mkdir(mode=0o700)
    for gpu, rows in enumerate(shards):
        fd = os.open(out / f"gpu{gpu}_items_private.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    result = {"stage": "fresh_behavior_shards", "code_commit": commit, "items": len(items),
              "source_digest_private": hashlib.sha256(raw).hexdigest(), "gpu_items": [len(row) for row in shards],
              "seed": seed, "max_prompt_tokens": longest, "max_model_len": max_model_len,
              "max_new_tokens": output_tokens, "conditions": ["none", "latest"],
              "uniqueness_status": "unknown", "quota_complete": summary["quota_complete"]}
    private_write(out / "manifest_private.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("strict", "out", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    result = create(strict=args.strict, out=args.out, tokenizer=tokenizer, commit=args.commit)
    print(json.dumps({key: result[key] for key in ("items", "gpu_items", "max_prompt_tokens", "max_new_tokens")}),
          flush=True)


if __name__ == "__main__":
    main()
