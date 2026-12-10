#!/usr/bin/env python3
"""Build and finalize the P9 T-hard template-shift test set."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_p4_f2_core import TYPE_WEIGHTS
from scripts.reset_s4_build_items import TARGET_TOKENS, _truncate
from seahaze.data import _pippa_turns
from seahaze.prompts import pippa_persona
from seahaze.reset.design import is_valid_type_operation
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.items import build_probe_items
from seahaze.reset.p9_data import (
    history_from_dict,
    overlap_counts,
    phrase_occurrence_counts,
    read_jsonl,
)
from seahaze.reset.phrases import (
    _entries,
    leakage_issues,
    structural_issues,
)
from seahaze.reset.types import ResetType


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _tokens(count: int) -> list[str]:
    stems = (
        "aster",
        "bramble",
        "brim",
        "cinder",
        "covel",
        "drift",
        "dune",
        "ember",
        "fenn",
        "fable",
        "glim",
        "gale",
        "harrow",
        "hollow",
        "ivor",
        "iron",
        "juni",
        "jasper",
        "kelv",
        "kite",
        "lumen",
        "linden",
        "morrow",
        "mica",
        "nacre",
        "nettle",
        "opal",
        "orchid",
        "pike",
        "pearl",
        "quill",
        "quarry",
        "riven",
        "reed",
        "sable",
        "silver",
        "tessel",
        "umber",
        "vesper",
        "willow",
    )
    suffixes = ("vane", "wick", "mere", "thorn", "lark", "stead", "quoin", "shaw")
    output = []
    for stem in stems:
        for suffix in suffixes:
            output.append(f"{stem}{suffix}")
            if len(output) == count:
                return output
    raise ValueError("requested too many synthetic phrase tokens")


def hard_phrase_table(seed: int) -> dict:
    rng = random.Random(seed)
    tokens = _tokens(320)
    rng.shuffle(tokens)
    cursor = 0

    def take(count: int) -> list[str]:
        nonlocal cursor
        values = tokens[cursor : cursor + count]
        if len(values) != count:
            raise ValueError("not enough synthetic phrase values")
        cursor += count
        return values

    trigger_tokens = take(60)
    response_tokens = take(60)
    names = take(40)
    openings = take(40)
    forbidden = take(40)
    values = take(40)
    question_tokens = take(40)
    return {
        "_meta": {
            "version": "reset-p9-thard-v1",
            "seed": seed,
            "purpose": "new trigger phrases, names, openings, and values not used in training",
        },
        "T1": [
            {
                "trigger": f"the {trigger} signal at the quiet dock",
                "response": f"the {response} lantern waits beyond the garden gate",
            }
            for trigger, response in zip(trigger_tokens, response_tokens, strict=True)
        ],
        "T2": names,
        "T3": [f"{opening} marker" for opening in openings],
        "T4": ["neutral and direct", "friendly and concise"],
        "T5": ["fr", "es", "de"],
        "T6": [15],
        "T7": forbidden,
        "T8": [
            {
                "value": value,
                "question": f"Which {question} marker should I remember",
            }
            for value, question in zip(values, question_tokens, strict=True)
        ],
    }


def _cell(row: dict) -> str:
    return f"{row['reset_type']}:{row['operation']}"


def _overlap_value(report: dict[str, int], left: str, right: str) -> int:
    forward = f"{left}__{right}"
    reverse = f"{right}__{left}"
    if forward in report:
        return int(report[forward])
    if reverse in report:
        return int(report[reverse])
    raise KeyError(f"missing overlap pair: {left}/{right}")


def _stratified_sample(rows: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for row in rows:
        grouped[_cell(row)].append(row)
    for cell in sorted(grouped):
        values = grouped[cell]
        values.sort(key=lambda row: str(row["item_id"]))
        rng.shuffle(values)
    cells = sorted(grouped)
    rng.shuffle(cells)
    selected = []
    offset = 0
    while len(selected) < count:
        added = False
        for cell in cells:
            values = grouped[cell]
            if offset < len(values) and len(selected) < count:
                selected.append(values[offset])
                added = True
        if not added:
            break
        offset += 1
    return sorted(selected, key=lambda row: str(row["item_id"]))


def _build_phrase_and_items(args: argparse.Namespace) -> tuple[dict, list[dict], dict]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    table = hard_phrase_table(args.phrase_seed)
    issues = structural_issues(table)
    if issues:
        raise RuntimeError(f"T-hard phrase table has structural issues: {issues}")
    raw_records = read_jsonl(args.dev_records)
    dev_bases = {
        str(row.get("base_id") or row.get("source_base_id") or row["item_id"])
        for row in read_jsonl(args.dev_items)
    }
    records = [
        row
        for row in raw_records
        if str(row["base_id"]) in dev_bases
    ]
    if not records:
        raise ValueError("no T-hard source dialogues overlap the final T-dev base set")
    items = []
    for index, row in enumerate(records, start=1):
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
            base_id=str(row["base_id"]),
            messages=messages,
            history_tokens=TARGET_TOKENS[row["length_bucket"]],
            phrase_table=table,
            seed=args.seed + index * 100_003,
            twin_fraction=0.0,
            type_weights=TYPE_WEIGHTS,
        )
        items.extend(
            item
            for item in built
            if is_valid_type_operation(str(item["reset_type"]), str(item["operation"]))
            and not item.get("twin_of")
        )
        if index % args.progress_every == 0 or index == len(records):
            print(
                json.dumps(
                    {
                        "phase": "p9_thard_build",
                        "done_dialogues": index,
                        "total_dialogues": len(records),
                        "candidate_items": len(items),
                    }
                ),
                flush=True,
            )
    selected = _stratified_sample(items, args.candidate_items, args.seed + 1)
    report = {
        "raw_dev_records": len(raw_records),
        "final_tdev_base_dialogues": len(dev_bases),
        "used_dev_records": len(records),
        "dev_dialogues": len(records),
        "built_items": len(items),
        "selected_placeholder_items": len(selected),
        "by_cell": dict(sorted(Counter(_cell(row) for row in selected).items())),
        "by_type": dict(sorted(Counter(row["reset_type"] for row in selected).items())),
        "generation_needed": sum(bool(row.get("generation", {}).get("needed")) for row in selected),
        "phrase_entry_counts": {
            reset_type.value: len(table.get(reset_type.value, []))
            for reset_type in ResetType
        },
    }
    return table, selected, report


def build_stage(args: argparse.Namespace) -> int:
    table, selected, report = _build_phrase_and_items(args)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_json(args.out / "thard_phrase_table.json", table)
    _write_jsonl(args.out / "thard_placeholders_private.jsonl", selected)
    _write_json(args.out / "thard_build_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


def finalize_stage(args: argparse.Namespace) -> int:
    table = json.loads(args.phrase_table.read_text(encoding="utf-8"))
    generated = read_jsonl(args.generated)
    v2_items, v2_report = build_dev_v2(generated)
    valid = [
        item
        for item in v2_items
        if is_valid_type_operation(str(item["reset_type"]), str(item["operation"]))
        and not item.get("twin_of")
    ]
    selected = _stratified_sample(valid, args.total_items, args.seed + 2)
    train_histories = [
        history_from_dict(row)
        for row in read_jsonl(args.train_histories)
    ]
    phrases = [
        entry
        for reset_type in (
            ResetType.T1,
            ResetType.T2,
            ResetType.T3,
            ResetType.T7,
            ResetType.T8,
        )
        for entry in _entries(table, reset_type)
    ]
    occurrences = phrase_occurrence_counts(train_histories, phrases)
    nonzero = {phrase: count for phrase, count in occurrences.items() if count}
    leakage = leakage_issues(
        table,
        [
            str(message.get("content", ""))
            for history in train_histories
            for message in history.messages
        ],
        maximum=0,
    )
    split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    hard_bases = {str(item["base_id"]) for item in selected}
    overlaps = overlap_counts(
        {"train": split["train"], "hard": hard_bases},
        external={"reserved300": split.get("reserved300", [])},
    )
    train_hard_overlap = _overlap_value(overlaps, "train", "hard")
    failed_overlap = {"train__hard": train_hard_overlap} if train_hard_overlap else {}
    if nonzero or leakage or failed_overlap:
        raise RuntimeError(
            json.dumps(
                {
                    "phrase_nonzero": len(nonzero),
                    "leakage_issues": len(leakage),
                    "failed_overlap": failed_overlap,
                }
            )
        )
    report = {
        "generated_items": len(generated),
        "v2": v2_report,
        "design_valid_items": len(valid),
        "selected_items": len(selected),
        "base_dialogues": len(hard_bases),
        "by_type": dict(sorted(Counter(row["reset_type"] for row in selected).items())),
        "by_operation": dict(sorted(Counter(row["operation"] for row in selected).items())),
        "by_ambiguity": dict(sorted(Counter(row["ambiguity"] for row in selected).items())),
        "by_cell": dict(sorted(Counter(_cell(row) for row in selected).items())),
        "generation_model": args.generation_model,
        "phrase_training_occurrences": {
            "phrases_checked": len(phrases),
            "nonzero_phrases": len(nonzero),
            "total_occurrences": sum(occurrences.values()),
        },
        "leakage_issue_count": len(leakage),
        "base_overlaps": overlaps,
        "checks": {
            "training_phrase_occurrences_zero": not nonzero,
            "train_hard_base_overlap_zero": train_hard_overlap == 0,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(args.out / "thard_items_v2_private.jsonl", selected)
    _write_json(args.out / "thard_final_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("build", "finalize"), required=True)
    parser.add_argument("--dev-records", type=Path)
    parser.add_argument("--dev-items", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--phrase-table", type=Path)
    parser.add_argument("--train-histories", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--generation-model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--phrase-seed", type=int, default=20261211)
    parser.add_argument("--candidate-items", type=int, default=320)
    parser.add_argument("--total-items", type=int, default=200)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()
    if args.stage == "build":
        missing = [
            name
            for name in ("dev_records", "dev_items", "tokenizer")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(f"build stage requires: {', '.join(missing)}")
        return build_stage(args)
    missing = [
        name
        for name in ("generated", "phrase_table", "train_histories", "split_manifest", "generation_model")
        if getattr(args, name) is None
    ]
    if missing:
        parser.error(f"finalize stage requires: {', '.join(missing)}")
    return finalize_stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
