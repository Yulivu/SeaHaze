#!/usr/bin/env python3
"""Compute aggregate Roleplay-Forums thread statistics without exposing text."""

from __future__ import annotations

import argparse
import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ADULT_SECTION_RE = re.compile(
    r"\b(?:erotic|erotica|sexual|taboo|fetish|noncon|non-con|nsfw|extreme|adult|smut|porn|vore|bondage|bdsm)\b",
    flags=re.IGNORECASE,
)
ADULT_TEXT_RE = re.compile(
    r"\b(?:nsfw|erotic|explicit sexual|sexual content|porn|smut|adult content)\b",
    flags=re.IGNORECASE,
)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data)

    def text(self) -> str:
        return " ".join(self.parts)


def clean_html(value: object) -> str:
    raw = html.unescape(str(value or ""))
    parser = _TextExtractor()
    parser.feed(raw)
    parser.close()
    return " ".join(parser.text().split())


def adult_marker(path: Path, title: object) -> bool:
    return bool(
        ADULT_SECTION_RE.search(path.stem)
        or ADULT_TEXT_RE.search(str(title or ""))
    )


def _read_columns(path: Path, desired: list[str]) -> pd.DataFrame:
    available = set(pq.ParquetFile(path).schema_arrow.names)
    columns = [column for column in desired if column in available]
    if "message" in desired and "message" not in available and "message_body" in available:
        columns.append("message_body")
    frame = pd.read_parquet(path, columns=columns).reset_index(drop=True)
    if "message" not in frame and "message_body" in frame:
        frame = frame.rename(columns={"message_body": "message"})
    if "thread_href" in frame:
        thread_ids = frame["thread_href"].fillna("").astype(str)
    elif "message_href" in frame:
        thread_ids = (
            frame["message_href"]
            .fillna("")
            .astype(str)
            .str.split("#", regex=False)
            .str[0]
            .str.split("?", regex=False)
            .str[0]
            .str.replace(r"/posts?/[^/]+/?$", "", regex=True)
            .str.replace(r"/post-[^/]+/?$", "", regex=True)
        )
    elif "thread_title" in frame:
        thread_ids = path.stem + "|" + frame["thread_title"].fillna("").astype(str)
    else:
        raise ValueError(f"cannot identify threads in {path.name}")
    frame["thread_key"] = thread_ids
    return frame


def _thread_stats(paths: list[Path]) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for index, path in enumerate(paths, start=1):
        frame = _read_columns(
            path,
            ["thread_href", "thread_title", "message_username", "message_href"],
        )
        for thread, selected in frame.groupby("thread_key", sort=False):
            users = {str(value) for value in selected["message_username"].dropna() if str(value)}
            record = stats.setdefault(
                str(thread),
                {
                    "messages": 0,
                    "users": set(),
                    "title": None,
                    "adult": False,
                },
            )
            record["messages"] += len(selected)
            record["users"].update(users)
            if record["title"] is None:
                titles = selected["thread_title"].dropna()
                record["title"] = str(titles.iloc[0]) if len(titles) else ""
            record["adult"] = bool(record["adult"] or adult_marker(path, record["title"]))
        print(json.dumps({"phase": "count_threads", "done": index, "total": len(paths)}), flush=True)
    return stats


def _eligible_texts(paths: list[Path], eligible: set[str]):
    for path in paths:
        frame = _read_columns(
            path,
            ["thread_href", "thread_title", "message", "message_href"],
        )
        selected = frame[frame["thread_key"].astype(str).isin(eligible)].copy()
        if selected.empty:
            continue
        selected["row_order"] = range(len(selected))
        selected = selected.sort_values(["thread_key", "row_order"], kind="stable")
        for thread, rows in selected.groupby("thread_key", sort=False):
            title = next((str(value) for value in rows["thread_title"].dropna()), "")
            text = "\n".join(value for value in (clean_html(item) for item in rows["message"]) if value)
            yield str(thread), title, text


def run(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    paths = sorted(args.dataset.glob("*.parquet"))
    if not paths:
        raise ValueError("dataset has no parquet files")
    stats = _thread_stats(paths)
    one_on_one = {
        thread
        for thread, record in stats.items()
        if len(record["users"]) == 2
    }
    long_one_on_one = {
        thread
        for thread in one_on_one
        if int(stats[thread]["messages"]) >= args.minimum_messages
    }
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    eligible_texts = list(_eligible_texts(paths, long_one_on_one))
    token_lengths = []
    for start in range(0, len(eligible_texts), args.batch_size):
        batch = eligible_texts[start : start + args.batch_size]
        encoded = tokenizer(
            [row[2] for row in batch],
            add_special_tokens=False,
            truncation=True,
            max_length=args.maximum_tokens + 1,
            return_length=True,
        )
        token_lengths.extend(int(value) for value in encoded["length"])
    in_token_window = sum(
        args.minimum_tokens <= value <= args.maximum_tokens
        for value in token_lengths
    )
    adult_long_one_on_one = sum(stats[thread]["adult"] for thread in long_one_on_one)
    total_threads = len(stats)
    total_messages = sum(int(record["messages"]) for record in stats.values())
    report = {
        "dataset": str(args.dataset),
        "parquet_files": len(paths),
        "threads": total_threads,
        "messages": total_messages,
        "threads_messages_ge_30": sum(
            int(record["messages"]) >= args.minimum_messages
            for record in stats.values()
        ),
        "one_on_one_threads": len(one_on_one),
        "one_on_one_fraction": len(one_on_one) / total_threads if total_threads else None,
        "one_on_one_messages_ge_30": len(long_one_on_one),
        "one_on_one_messages_ge_30_fraction": (
            len(long_one_on_one) / len(one_on_one) if one_on_one else None
        ),
        "one_on_one_messages_ge_30_tokens_3k_32k": in_token_window,
        "one_on_one_messages_ge_30_tokens_3k_32k_fraction": (
            in_token_window / len(token_lengths) if token_lengths else None
        ),
        "adult_marker_one_on_one_messages_ge_30": adult_long_one_on_one,
        "adult_marker_one_on_one_messages_ge_30_fraction": (
            adult_long_one_on_one / len(long_one_on_one) if long_one_on_one else None
        ),
        "definitions": {
            "one_on_one": "thread has exactly two non-empty message usernames",
            "adult_marker": "adult keyword in source filename or thread title",
            "tokens": "stripped-HTML concatenated messages, tokenizer without special tokens",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "c5_forum_stats.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
    parser.add_argument("--batch-size", type=int, default=32)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
