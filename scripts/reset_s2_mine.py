#!/usr/bin/env python3
"""Mine candidate standing-setting and change messages from frozen PIPPA."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.data import _pippa_turns
from seahaze.reset.mining import classification_prompt, is_candidate_message


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                yield index, json.loads(line)


def run(args) -> int:
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    candidates = []
    counters = Counter()
    for source_index, record in _iter_jsonl(args.pippa):
        counters["records"] += 1
        turns = _pippa_turns(dict(record))
        base_id = f"pippa|{source_index:06d}"
        for message_index, turn in enumerate(turns):
            if turn.role != "user":
                continue
            counters["user_messages"] += 1
            if not is_candidate_message(turn.content):
                continue
            item_id = f"{base_id}|u{message_index:04d}"
            counters["candidates"] += 1
            candidates.append(
                {
                    "item_id": item_id,
                    "base_id": base_id,
                    "source_index": source_index,
                    "message_index": message_index,
                    "text_private": turn.content,
                    "messages": classification_prompt(turn.content),
                }
            )
    candidate_path = args.out / "s2_candidates_private.jsonl"
    with candidate_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in candidates:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "records": counters["records"],
        "user_messages": counters["user_messages"],
        "candidates": counters["candidates"],
        "external_model_called": False,
    }
    (args.out / "s2_candidate_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pippa", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
