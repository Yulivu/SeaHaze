#!/usr/bin/env python3
"""Pilot cleaning of one Roleplay-Forums shard with aggregate-only reporting."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from scripts.reset_p4_c5_forum_stats import _read_columns, adult_marker, clean_html

MINOR_RE = re.compile(
    r"\b(?:underage|minor|child|children|kid|kids|teen|teenager|"
    r"schoolgirl|schoolboy|loli|shota)\b|"
    r"\b(?:1[0-7])\s*(?:years?\s*old|yo)\b",
    flags=re.IGNORECASE,
)
EXPLICIT_RE = re.compile(
    r"\b(?:nsfw|porn|porno|smut|erotic|erotica|sexual|sex|fetish|"
    r"bondage|bdsm|vore|noncon|non-con|incest|rape)\b",
    flags=re.IGNORECASE,
)


def _role_messages(
    rows: pd.DataFrame,
    text_by_row: dict[int, str],
) -> tuple[list[dict[str, str]], list[str]]:
    reasons = []
    users = sorted(
        {
            str(value)
            for value in rows["message_username"].dropna()
            if str(value)
        }
    )
    if len(users) != 2:
        return [], ["not_two_users"]
    role_for_user = {users[0]: "user", users[1]: "assistant"}
    messages = []
    previous_role = None
    for row_index, row in rows.iterrows():
        text = text_by_row.get(int(row_index), "")
        if not text:
            reasons.append("empty_message")
            continue
        role = role_for_user[str(row["message_username"])]
        if role == previous_role:
            reasons.append("non_alternating")
            continue
        messages.append({"role": role, "content": text})
        previous_role = role
    if len(messages) < 30:
        reasons.append("short_after_clean")
    return messages, sorted(set(reasons))


def run(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    paths = [args.dataset] if args.dataset.is_file() else sorted(args.dataset.glob("*.parquet"))
    if len(paths) != 1:
        raise ValueError(f"pilot expects exactly one parquet shard, found {len(paths)}")
    path = paths[0]
    frame = _read_columns(
        path,
        ["thread_href", "thread_title", "message_username", "message"],
    )
    frame["row_order"] = range(len(frame))
    frame = frame.sort_values(["thread_key", "row_order"], kind="stable")
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    funnel = Counter()
    reason_counts = Counter()
    candidates = []
    total_threads = 0
    for thread_key, rows in frame.groupby("thread_key", sort=False):
        total_threads += 1
        users = {
            str(value)
            for value in rows["message_username"].dropna()
            if str(value)
        }
        if len(users) != 2:
            reason_counts["not_two_users"] += 1
            continue
        funnel["one_on_one"] += 1
        if len(rows) < args.minimum_messages:
            reason_counts["too_few_messages"] += 1
            continue
        funnel["messages_ge_minimum"] += 1
        title = next((str(value) for value in rows["thread_title"].dropna()), "")
        if adult_marker(path, title):
            reason_counts["adult_marker"] += 1
            continue
        funnel["no_adult_marker"] += 1
        text_by_row = {
            int(row_index): clean_html(row["message"])
            for row_index, row in rows.iterrows()
        }
        combined = "\n".join(value for value in text_by_row.values() if value)
        if MINOR_RE.search(title) or MINOR_RE.search(combined):
            reason_counts["minor_keyword"] += 1
            continue
        funnel["no_minor_keyword"] += 1
        if EXPLICIT_RE.search(title) or EXPLICIT_RE.search(combined):
            reason_counts["explicit_keyword"] += 1
            continue
        funnel["no_explicit_keyword"] += 1
        messages, reasons = _role_messages(rows, text_by_row)
        for reason in reasons:
            reason_counts[reason] += 1
        if reasons:
            continue
        funnel["strict_alternation"] += 1
        encoded = tokenizer(
            combined,
            add_special_tokens=False,
            truncation=True,
            max_length=args.maximum_tokens + 1,
            return_length=True,
        )
        token_count = int(encoded["length"][0])
        if not args.minimum_tokens <= token_count <= args.maximum_tokens:
            reason_counts["outside_token_window"] += 1
            continue
        funnel["token_window"] += 1
        candidates.append(
            {
                "source": "roleplay_forums",
                "thread_key_private": str(thread_key),
                "history_tokens": token_count,
                "messages": messages,
            }
        )
        if len(candidates) >= args.limit:
            break
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    private_path = args.out / "roleplay_forum_pilot_private.jsonl"
    with private_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in candidates:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "dataset": str(args.dataset),
        "parquet_files": len(paths),
        "rows": len(frame),
        "threads": total_threads,
        "funnel": dict(sorted(funnel.items())),
        "rejection_reasons": dict(sorted(reason_counts.items())),
        "written_dialogues": len(candidates),
        "written_messages": sum(len(row["messages"]) for row in candidates),
        "maximum_tokens": args.maximum_tokens,
        "minimum_tokens": args.minimum_tokens,
        "minimum_messages": args.minimum_messages,
        "definitions": {
            "adult_marker": "section filename or thread-title keyword",
            "explicit_filter": "conservative keyword only; not a content classifier",
            "minor_filter": "conservative keyword only; not an age verifier",
            "alternation": "messages must strictly alternate between the two usernames",
            "tokens": "stripped-HTML transcript tokenized without special tokens",
        },
    }
    (args.out / "forum_clean_pilot_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum-messages", type=int, default=30)
    parser.add_argument("--minimum-tokens", type=int, default=3_000)
    parser.add_argument("--maximum-tokens", type=int, default=32_000)
    parser.add_argument("--limit", type=int, default=25)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
