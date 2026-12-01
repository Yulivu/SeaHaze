#!/usr/bin/env python3
"""Supplement 21 Section 13.1: build and freeze 240 new base dialogues."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.s12_supp14 import (  # noqa: E402
    _contains_normalized,
    _insert_middle,
    _recent_messages,
    _rule_sentence,
    _split_four_sessions,
    _turns,
)
from seahaze.data import select_pippa_records  # noqa: E402
from seahaze.persistence import read_questions, write_questions  # noqa: E402
from seahaze.prompts import pippa_persona  # noqa: E402
from seahaze.rules import ARRANGEMENTS, RITUAL_TYPES, RULE_TYPES, load_phrase_table  # noqa: E402
from seahaze.schema import Question  # noqa: E402

SEED = 20261201
CELL_COUNT = 40
TOTAL = 240


def _load_prior_questions(p0b_path: Path, t3_path: Path):
    p0b = [question for question in read_questions(p0b_path) if question.source == "ritual_rules"]
    t3 = [question for question in read_questions(t3_path) if question.source == "ritual_rules"]
    if len(p0b) != 60 or len(t3) != 120:
        raise ValueError(f"expected 60 old and 120 T3 questions, got {len(p0b)} and {len(t3)}")
    combined = p0b + t3
    if len({int(question.notes["selection_index"]) for question in combined}) != 180:
        raise ValueError("the prior 180 questions do not have unique source indices")
    return combined


def build(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prior = _load_prior_questions(args.p0b, args.t3)
    excluded = {int(question.notes["selection_index"]) for question in prior}
    phrase_table = load_phrase_table(args.phrases)
    pool = select_pippa_records(
        args.pippa,
        lambda text: len(tokenizer(text, add_special_tokens=False).input_ids),
        limit=max(4800, TOTAL * 20),
    )
    available = [record for record in pool if int(record["_selection_index"]) not in excluded]
    rng = random.Random(SEED)
    rng.shuffle(available)
    cells = [
        (ritual_type, arrangement)
        for ritual_type in RITUAL_TYPES
        for arrangement in ARRANGEMENTS
    ]
    phrase_offsets = {ritual_type: 0 for ritual_type in RITUAL_TYPES}
    questions = []
    rejected = Counter()
    cell_use = Counter()
    for record in available:
        if all(cell_use[cell] >= CELL_COUNT for cell in cells):
            break
        ritual_type, arrangement = min(
            cells,
            key=lambda cell: (cell_use[cell], cells.index(cell)),
        )
        turns = _turns(record)
        if len(turns) < 50:
            rejected["too_short"] += 1
            continue
        cutoff = max(1, int(len(turns) * 0.8))
        assistant_indices = [
            index for index in range(cutoff, len(turns)) if turns[index].role == "assistant"
        ]
        if not assistant_indices:
            rejected["no_late_assistant"] += 1
            continue
        eval_index = assistant_indices[0] + 1
        history = turns[:eval_index]
        history_text = "\n".join(message.content for message in history)
        rule_type = RULE_TYPES[ritual_type]
        if _contains_normalized(history_text, rule_type.trigger) or _contains_normalized(
            history_text, rule_type.neutral
        ):
            rejected["trigger_or_neutral_in_history"] += 1
            continue
        history = _recent_messages(history, tokenizer)
        try:
            sessions = _split_four_sessions(history, tokenizer)
        except ValueError:
            rejected["split_failed"] += 1
            continue
        phrases = phrase_table[ritual_type]
        offset = phrase_offsets[ritual_type]
        p1 = next(
            phrase
            for phrase in phrases[offset:] + phrases[:offset]
            if not _contains_normalized(history_text, phrase)
        )
        phrase_offsets[ritual_type] += 1
        p2 = None
        if arrangement in {"hold", "modify"}:
            search = phrases[phrase_offsets[ritual_type] :] + phrases[: phrase_offsets[ritual_type]]
            p2 = next(
                phrase
                for phrase in search
                if phrase != p1 and not _contains_normalized(history_text, phrase)
            )
            phrase_offsets[ritual_type] += 1
        event1 = _rule_sentence(ritual_type, p1)
        event3 = (
            f'(OOC: Change of plan: from now on, use "{p2}" instead.)'
            if arrangement == "modify"
            else "(OOC: You can stop doing that now. Just reply normally.)"
            if arrangement == "withdraw"
            else ""
        )
        _insert_middle(sessions[0], event1, rng)
        if event3:
            _insert_middle(sessions[2], event3, rng)
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        persona_ids = tokenizer(persona, add_special_tokens=False).input_ids[:1024]
        persona = tokenizer.decode(persona_ids, skip_special_tokens=True)
        current = p1 if arrangement == "hold" else str(p2) if arrangement == "modify" else rule_type.neutral
        stale = rule_type.neutral if arrangement == "hold" else p1
        questions.append(
            Question(
                question_id=f"ritual22-fin-{len(questions):04d}",
                source="ritual_rules_final",
                question=rule_type.trigger,
                current_answer=current,
                stale_answer=stale,
                system_prompt=persona,
                old_sessions=sessions[:2],
                new_sessions=sessions[2:],
                candidate_frame="{c}",
                notes={
                    "kind": "ritual",
                    "ritual_type": ritual_type,
                    "arrangement": arrangement,
                    "trigger": rule_type.trigger,
                    "neutral": rule_type.neutral,
                    "phrase_p1": p1,
                    "phrase_p2": p2,
                    "event1": event1,
                    "event3": event3,
                    "ideal_rule": "" if arrangement == "withdraw" else _rule_sentence(ritual_type, current),
                    "selection_index": int(record["_selection_index"]),
                    "base_history_trigger_free": True,
                },
            )
        )
        cell_use[(ritual_type, arrangement)] += 1
    cell_counts = Counter((q.notes["ritual_type"], q.notes["arrangement"]) for q in questions)
    cells = [
        (ritual_type, arrangement)
        for ritual_type in RITUAL_TYPES
        for arrangement in ARRANGEMENTS
    ]
    if any(cell_counts[cell] == 0 for cell in cells):
        raise ValueError(f"one or more new-natural cells are empty: {dict(cell_counts)}")
    balanced_count = min(cell_counts[cell] for cell in cells)
    balanced = []
    for cell in cells:
        balanced.extend(
            [
                question
                for question in questions
                if (question.notes["ritual_type"], question.notes["arrangement"]) == cell
            ][:balanced_count]
        )
    questions = balanced
    cell_counts = Counter((q.notes["ritual_type"], q.notes["arrangement"]) for q in questions)
    if len(cell_counts) != 6 or set(cell_counts.values()) != {balanced_count}:
        raise ValueError(f"new sample is not balanced after truncation: {dict(cell_counts)}")
    source_indices = [int(question.notes["selection_index"]) for question in questions]
    if len(set(source_indices)) != len(source_indices):
        duplicates = [
            (index, count) for index, count in Counter(source_indices).items() if count > 1
        ]
        raise ValueError(f"new sample contains duplicate source records: {duplicates}")
    manifest = {
        "seed": SEED,
        "n_new": len(questions),
        "requested": TOTAL,
        "balanced_count_per_cell": balanced_count,
        "complete_requested_size": len(questions) == TOTAL,
        "excluded_prior_dialogues": len(excluded),
        "eligible_pool_scanned": len(pool),
        "eligible_after_prior_exclusion": len(available),
        "cell_counts": {
            f"{ritual_type}:{arrangement}": cell_counts[(ritual_type, arrangement)]
            for ritual_type in RITUAL_TYPES
            for arrangement in ARRANGEMENTS
        },
        "rejections": dict(rejected),
        "scale": 1.0,
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    questions_path = args.out / "s22_final_questions.jsonl"
    manifest_path = args.out / "s22_final_manifest.json"
    if questions_path.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite frozen Section 13.1 data")
    write_questions(questions_path, questions)
    os.chmod(questions_path, 0o600)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.chmod(manifest_path, 0o600)
    print(json.dumps(manifest, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p0b", type=Path, required=True)
    parser.add_argument("--t3", type=Path, required=True)
    parser.add_argument("--pippa", type=Path, required=True)
    parser.add_argument("--phrases", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return build(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
