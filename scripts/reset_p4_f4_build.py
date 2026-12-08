#!/usr/bin/env python3
"""Build a small phrase-sampling invariance set from saved dev dialogues."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_s4_build_items import TARGET_TOKENS, _truncate
from seahaze.data import _pippa_turns
from seahaze.prompts import pippa_persona
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.items import build_probe_items
from seahaze.reset.phrases import load_phrase_table


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_even(rows: list[dict], total: int, seed: int) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["reset_type"])].append(row)
    rng = random.Random(seed)
    for values in grouped.values():
        values.sort(key=lambda row: str(row["item_id"]))
        rng.shuffle(values)
    selected = []
    offset = 0
    types = sorted(grouped)
    while len(selected) < total:
        added = False
        for reset_type in types:
            values = grouped[reset_type]
            if offset < len(values) and len(selected) < total:
                selected.append(values[offset])
                added = True
        if not added:
            break
        offset += 1
    return sorted(selected, key=lambda row: str(row["item_id"]))


def run(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    table = load_phrase_table(args.table)
    dialogues = _read_jsonl(args.dev)
    random.Random(args.seed).shuffle(dialogues)
    candidates = []
    for index, row in enumerate(dialogues[: args.dialogues], start=1):
        record = row["record_private"]
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        messages = [{"role": "system", "content": persona}]
        messages.extend(turn.as_chat() for turn in _pippa_turns(record))
        messages = _truncate(tokenizer, messages, TARGET_TOKENS[row["length_bucket"]])
        built = build_probe_items(
            base_id=f"f4|{row['base_id']}",
            messages=messages,
            history_tokens=TARGET_TOKENS[row["length_bucket"]],
            phrase_table=table,
            seed=args.seed + int(row["source_index"]),
            twin_fraction=0.0,
        )
        candidates.extend(
            item
            for item in built
            if not item.get("generation", {}).get("needed")
            and item.get("operation") in {"keep", "control"}
        )
        if index % args.progress_every == 0 or index == min(args.dialogues, len(dialogues)):
            print(
                json.dumps(
                    {
                        "phase": "p4_f4_build",
                        "dialogues_done": index,
                        "candidates": len(candidates),
                    }
                ),
                flush=True,
            )
    seen = set()
    unique = []
    for item in candidates:
        item_id = str(item["item_id"])
        if item_id not in seen:
            seen.add(item_id)
            unique.append(item)
    v2_items, v2_report = build_dev_v2(unique)
    selected = select_even(v2_items, args.target_items, args.seed + 1)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "f4_items_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in selected:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "source_dialogues_read": min(args.dialogues, len(dialogues)),
        "candidate_items": len(unique),
        "selected_items": len(selected),
        "base_dialogues": len({row["base_id"] for row in selected}),
        "by_type": dict(sorted(Counter(row["reset_type"] for row in selected).items())),
        "by_operation": dict(sorted(Counter(row["operation"] for row in selected).items())),
        "v2": v2_report,
        "seed": args.seed,
    }
    (args.out / "f4_build_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--dialogues", type=int, default=200)
    parser.add_argument("--target-items", type=int, default=100)
    parser.add_argument("--progress-every", type=int, default=20)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
