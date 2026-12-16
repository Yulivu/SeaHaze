#!/usr/bin/env python3
"""Prepare the small packaged release demo set from the core3 main table.

Selects two deterministic items per core3 type x operation cell whose saved
Qwen ``none`` and ``v4-given`` replies are valid and shorter than the official
64-token budget (tokenized reply length <= --max-reply-tokens).  The fresh
empty-directory demo then runs the official protocol (greedy, thinking off,
max 64 tokens) and compares its aggregate against the saved main-table rows
for the same item IDs.

Private dialogue text is written only to the private output directory; this
script prints aggregate counts and item IDs only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_bytes())


def dump_private(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--behavior-dir", type=Path, required=True,
                    help="core3 scale1 behavior/qwen directory with per-item rows")
    ap.add_argument("--tokenizer-model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--max-reply-tokens", type=int, default=48)
    ap.add_argument("--seed", default="20261216-release-demo")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    release = load(args.release)
    items = release["items"] if isinstance(release, dict) else release
    rows = {}
    for path in sorted(args.behavior_dir.glob("*.json")):
        if path.name in ("summary.json", "report.json"):
            continue
        row = load(path)
        if isinstance(row, dict) and "item_id" in row and row.get("condition") in ("none", "v4-given"):
            rows[(row["item_id"], row["condition"])] = row
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_model), local_files_only=True)

    def reply_tokens(row) -> int:
        text = row.get("reply")
        if not isinstance(text, str) or not text:
            return 10**9
        return len(tokenizer.encode(text, add_special_tokens=False))

    cells = {}
    for item in items:
        if item.get("operation") not in ("revoke", "revise"):
            continue
        cell = (item.get("reset_type"), item.get("operation"))
        cells.setdefault(cell, []).append(item)

    chosen = []
    cell_counts = {}
    for cell in sorted(cells):
        def rank(item):
            key = f"{args.seed}:{cell[0]}:{cell[1]}:{item['item_id']}".encode()
            return hashlib.sha256(key).hexdigest(), item["item_id"]

        eligible = []
        for item in sorted(cells[cell], key=rank):
            iid = item["item_id"]
            r_none = rows.get((iid, "none"))
            r_given = rows.get((iid, "v4-given"))
            if not r_none or not r_given:
                continue
            if not (r_none.get("valid") and r_given.get("valid")):
                continue
            if (reply_tokens(r_none) <= args.max_reply_tokens
                    and reply_tokens(r_given) <= args.max_reply_tokens):
                eligible.append(item)
            if len(eligible) >= args.per_cell:
                break
        cell_counts[f"{cell[0]}:{cell[1]}"] = len(eligible)
        chosen.extend(eligible)
    chosen.sort(key=lambda it: it["item_id"])

    expected = {}
    for condition in ("none", "v4-given"):
        per_item = {}
        for item in chosen:
            row = rows[(item["item_id"], condition)]
            per_item[item["item_id"]] = {
                "gated": bool(row.get("gated")),
                "raw": bool(row.get("raw")),
                "valid": bool(row.get("valid")),
                "old_match": bool(row.get("old_match")),
                "new_match": bool(row.get("new_match")),
                "output_chars": len(row.get("reply", "")),
            }
        present = len(per_item)
        expected[condition] = {
            "n": len(chosen),
            "present": present,
            "pass": sum(1 for v in per_item.values() if v["gated"]),
            "valid": sum(1 for v in per_item.values() if v["valid"]),
            "invalid": sum(1 for v in per_item.values() if not v["valid"]),
            "raw": sum(1 for v in per_item.values() if v["raw"]),
            "per_item": per_item,
        }

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    dump_private(args.out / "items_private.json", {
        "version": "release-demo-v1",
        "seed": args.seed,
        "max_reply_tokens_for_selection": args.max_reply_tokens,
        "items": chosen,
    })
    dump_private(args.out / "expected_main_table.json", {
        "source": "core3 scale1 behavior qwen none/v4-given",
        "seed": args.seed,
        "item_ids": [it["item_id"] for it in chosen],
        "conditions": expected,
    })
    print(json.dumps({
        "stage": "release_demo_prepare",
        "items": len(chosen),
        "cells": len(cell_counts),
        "per_cell_selected": cell_counts,
        "summary": {
            cond: {k: v for k, v in values.items() if k != "per_item"}
            for cond, values in expected.items()
        },
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
