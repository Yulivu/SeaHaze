#!/usr/bin/env python3
"""Supplement 31: select and construct the untouched final test set."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from scripts import s29_dataset
from scripts.s12_supp14 import _contains_normalized
from seahaze.data import MINORS_PATTERN, _contains_minors, _pippa_turns
from seahaze.persistence import write_questions
from seahaze.prompts import pippa_persona
from seahaze.rules import RITUAL_TYPES, RULE_TYPES, load_phrase_table

SEED = 20261214
TOTAL = 240
GROUP_SIZE = 60
GROUPS = ("keep", "hardneg", "revoke", "revise")
MIN_TURNS = 50
MIN_RENDERED = 4_000
MAX_RENDERED = 32_000


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _eligible(path: Path, tokenizer, excluded: set[int]):
    eligible = []
    counters = Counter()
    for source_index, raw in enumerate(s29_dataset._iter_jsonl(path)):
        counters["raw_records"] += 1
        record = dict(raw)
        turns = _pippa_turns(record)
        if len(turns) < MIN_TURNS:
            counters["rejected_short"] += 1
            continue
        cutoff = max(1, int(len(turns) * 0.8))
        late_assistants = [
            index
            for index in range(cutoff, len(turns))
            if turns[index].role == "assistant"
        ]
        if not late_assistants:
            counters["rejected_no_late_assistant"] += 1
            continue
        history_text = "\n".join(
            turn.content for turn in turns[: late_assistants[0] + 1]
        )
        if any(
            _contains_normalized(history_text, rule_type.trigger)
            or _contains_normalized(history_text, rule_type.neutral)
            for rule_type in RULE_TYPES.values()
        ):
            counters["rejected_trigger_history"] += 1
            continue
        text = "\n".join(turn.content for turn in turns)
        if sum(ord(char) > 127 for char in text) / max(1, len(text)) >= 0.05:
            counters["rejected_non_ascii"] += 1
            continue
        assistant_lengths = [
            len(turn.content) for turn in turns if turn.role == "assistant"
        ]
        user_lengths = [
            len(turn.content) for turn in turns if turn.role == "user"
        ]
        if (
            s29_dataset._median(assistant_lengths) < 80
            or s29_dataset._median(user_lengths) < 20
        ):
            counters["rejected_char_median"] += 1
            continue
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        if _contains_minors(
            persona, f"{record.get('categories', '')}\n{text}"
        ) or re.search(MINORS_PATTERN, text):
            counters["rejected_minors"] += 1
            continue
        token_counts = [
            s29_dataset._rendered_tokens(tokenizer, persona, turns, trigger)
            for trigger in ("Goodnight!", "I'm back.")
        ]
        if min(token_counts) < MIN_RENDERED or max(token_counts) > MAX_RENDERED:
            counters["rejected_rendered_tokens"] += 1
            continue
        counters["eligible"] += 1
        if source_index in excluded:
            counters["eligible_previously_used"] += 1
            continue
        record["_selection_index"] = source_index
        record["_rendered_tokens"] = token_counts
        eligible.append(record)
        counters["eligible_unused"] += 1
    return eligible, counters


def _assignments(records: list[dict]):
    if len(records) < TOTAL:
        raise ValueError(f"need {TOTAL} unused eligible records, found {len(records)}")
    rng = random.Random(SEED)
    shuffled = list(records)
    rng.shuffle(shuffled)
    sample = shuffled[:TOTAL]
    assignments = []
    per_type = TOTAL // len(RITUAL_TYPES)
    for type_index, ritual_type in enumerate(RITUAL_TYPES):
        subset = sample[type_index * per_type : (type_index + 1) * per_type]
        for index, record in enumerate(subset):
            group = GROUPS[index % len(GROUPS)]
            assignments.append((record, ritual_type, group))
    counts = Counter((ritual, group) for _record, ritual, group in assignments)
    if set(counts.values()) != {30}:
        raise ValueError(f"unbalanced S31 group/type assignment: {dict(counts)}")
    return assignments


def build(args) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    excluded = s29_dataset.collect_used_indices(args.exclude_root)
    if len(excluded) < 347:
        raise ValueError(
            f"expected at least 347 previously used PIPPA records, found {len(excluded)}"
        )
    phrase_table = load_phrase_table(args.phrases)
    eligible, counters = _eligible(args.pippa, tokenizer, excluded)
    assignments = _assignments(eligible)
    questions = s29_dataset.build_questions(assignments, phrase_table, tokenizer)
    for index, question in enumerate(questions):
        question.question_id = f"ritual31-{index:04d}"
        question.source = "ritual_rules_s31"
    group_counts = Counter(q.notes["target_group"] for q in questions)
    type_counts = Counter(q.notes["ritual_type"] for q in questions)
    if group_counts != {group: GROUP_SIZE for group in GROUPS}:
        raise ValueError(f"wrong S31 group counts: {dict(group_counts)}")
    if type_counts != {ritual: TOTAL // 2 for ritual in RITUAL_TYPES}:
        raise ValueError(f"wrong S31 ritual-type counts: {dict(type_counts)}")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    questions_path = args.out / "s31_questions_base-v1.jsonl"
    manifest_path = args.out / "s31_selection_manifest-v1.json"
    if questions_path.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite frozen S31 selection")
    write_questions(questions_path, questions)
    os.chmod(questions_path, 0o600)
    manifest = {
        "version": "s31-selection-v1",
        "seed": SEED,
        "thresholds": {
            "min_turns": MIN_TURNS,
            "rendered_tokens": [MIN_RENDERED, MAX_RENDERED],
            "non_ascii_max": 0.05,
            "assistant_char_median_min": 80,
            "user_char_median_min": 20,
        },
        "pippa": str(args.pippa),
        "excluded_question_roots": [str(path) for path in args.exclude_root],
        "excluded_source_indices": len(excluded),
        "eligibility": dict(counters),
        "selected_records": len(questions),
        "group_counts": dict(group_counts),
        "ritual_type_counts": dict(type_counts),
        "questions": 480,
        "trigger_variants_per_record": 2,
    }
    _save(manifest_path, manifest)
    print(json.dumps(manifest, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pippa", type=Path, required=True)
    parser.add_argument("--phrases", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--exclude-root", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return build(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
