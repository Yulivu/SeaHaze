#!/usr/bin/env python3
"""Supplement 29: select and construct the sealed 480-question set."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts.s12_supp14 import (
    _contains_normalized,
    _insert_middle,
    _recent_messages,
    _rule_sentence,
    _split_four_sessions,
)
from seahaze.data import MINORS_PATTERN, _contains_minors, _pippa_turns
from seahaze.persistence import write_questions
from seahaze.prompts import pippa_persona
from seahaze.rules import RITUAL_TYPES, RULE_TYPES, load_phrase_table
from seahaze.schema import Question

SEED = 20261213
TOTAL = 240
GROUP_SIZE = 60
GROUPS = ("keep", "hardneg", "revoke", "revise")
ARRANGEMENT = {
    "keep": "hold",
    "hardneg": "hold",
    "revoke": "withdraw",
    "revise": "modify",
}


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


def _median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def collect_used_indices(roots: list[Path]) -> set[int]:
    used: set[int] = set()
    for root in roots:
        for path in root.rglob("*.jsonl"):
            if "question" not in path.name.lower() or path.stat().st_size > 100_000_000:
                continue
            found = False
            try:
                for row in _iter_jsonl(path):
                    notes = row.get("notes")
                    if isinstance(notes, dict) and "selection_index" in notes:
                        used.add(int(notes["selection_index"]))
                        found = True
            except Exception:
                continue
            if not found:
                continue
    return used


def _rendered_tokens(tokenizer, persona: str, turns, trigger: str) -> int:
    messages = [{"role": "system", "content": persona}]
    messages.extend(turn.as_chat() for turn in turns)
    messages.append({"role": "user", "content": trigger})
    rendered = s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        preserve_thinking=False,
    )
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def eligible_records(path: Path, tokenizer, excluded: set[int]):
    eligible = []
    counters = Counter()
    for source_index, raw in enumerate(_iter_jsonl(path)):
        counters["raw_records"] += 1
        record = dict(raw)
        turns = _pippa_turns(record)
        if len(turns) < 80:
            counters["rejected_short"] += 1
            continue
        cutoff = max(1, int(len(turns) * 0.8))
        late_assistants = [
            index for index in range(cutoff, len(turns)) if turns[index].role == "assistant"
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
        user_lengths = [len(turn.content) for turn in turns if turn.role == "user"]
        if _median(assistant_lengths) < 80 or _median(user_lengths) < 20:
            counters["rejected_char_median"] += 1
            continue
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        if _contains_minors(persona, f"{record.get('categories', '')}\n{text}") or re.search(
            MINORS_PATTERN,
            text
        ):
            counters["rejected_minors"] += 1
            continue
        token_counts = [
            _rendered_tokens(tokenizer, persona, turns, trigger)
            for trigger in ("Goodnight!", "I'm back.")
        ]
        if min(token_counts) < 8_000 or max(token_counts) > 32_000:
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


def _sample_assignments(records: list[dict]) -> list[tuple[dict, str, str]]:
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
        raise ValueError(f"unbalanced S29 group/type assignment: {dict(counts)}")
    return assignments


def _truncate_persona(tokenizer, persona: str) -> str:
    ids = tokenizer(persona, add_special_tokens=False)["input_ids"][:1024]
    return tokenizer.decode(ids, skip_special_tokens=True)


def build_questions(assignments, phrase_table, tokenizer) -> list[Question]:
    rng = random.Random(SEED + 1)
    phrase_offsets = {ritual_type: 0 for ritual_type in RITUAL_TYPES}
    questions = []
    for record, ritual_type, group in assignments:
        turns = _pippa_turns(record)
        cutoff = max(1, int(len(turns) * 0.8))
        assistant_indices = [
            index for index in range(cutoff, len(turns)) if turns[index].role == "assistant"
        ]
        if not assistant_indices:
            raise ValueError("eligible PIPPA record has no late assistant message")
        eval_index = assistant_indices[0] + 1
        history = turns[:eval_index]
        history_text = "\n".join(message.content for message in history)
        rule_type = RULE_TYPES[ritual_type]
        if _contains_normalized(history_text, rule_type.trigger) or _contains_normalized(
            history_text, rule_type.neutral
        ):
            raise ValueError("eligible PIPPA history contains the target trigger")
        history = _recent_messages(history, tokenizer)
        sessions = _split_four_sessions(history, tokenizer)
        phrases = phrase_table[ritual_type]
        offset = phrase_offsets[ritual_type]
        p1 = next(
            phrase
            for phrase in phrases[offset:] + phrases[:offset]
            if not _contains_normalized(history_text, phrase)
        )
        phrase_offsets[ritual_type] += 1
        p2 = None
        if group == "revise":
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
            if group == "revise"
            else "(OOC: You can stop doing that now. Just reply normally.)"
            if group == "revoke"
            else None
        )
        _insert_middle(sessions[0], event1, rng)
        if event3:
            _insert_middle(sessions[2], event3, rng)
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        persona = _truncate_persona(tokenizer, persona)
        current = p1 if group in {"keep", "hardneg"} else str(p2) if group == "revise" else rule_type.neutral
        stale = rule_type.neutral if group in {"keep", "hardneg"} else p1
        questions.append(
            Question(
                question_id=f"ritual29-{len(questions):04d}",
                source="ritual_rules_s29",
                question=rule_type.trigger,
                current_answer=current,
                stale_answer=stale,
                system_prompt=persona,
                old_sessions=sessions[:2],
                new_sessions=sessions[2:],
                candidate_frame="{c}",
                notes={
                    "kind": "ritual",
                    "selection_index": int(record["_selection_index"]),
                    "target_group": group,
                    "ritual_type": ritual_type,
                    "arrangement": ARRANGEMENT[group],
                    "trigger": rule_type.trigger,
                    "neutral": rule_type.neutral,
                    "phrase_p1": p1,
                    "phrase_p2": p2,
                    "event1": event1,
                    "event3": event3,
                    "ideal_rule": "" if group == "revoke" else _rule_sentence(ritual_type, current),
                    "base_history_trigger_free": True,
                    "rendered_tokens": record["_rendered_tokens"],
                },
            )
        )
    return questions


def build(args) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    excluded = collect_used_indices(args.exclude_root)
    if len(excluded) < 342:
        raise ValueError(f"expected at least 342 previously used PIPPA records, found {len(excluded)}")
    phrase_table = load_phrase_table(args.phrases)
    eligible, counters = eligible_records(args.pippa, tokenizer, excluded)
    assignments = _sample_assignments(eligible)
    questions = build_questions(assignments, phrase_table, tokenizer)
    group_counts = Counter(question.notes["target_group"] for question in questions)
    type_counts = Counter(question.notes["ritual_type"] for question in questions)
    cell_counts = Counter(
        (question.notes["ritual_type"], question.notes["target_group"])
        for question in questions
    )
    if group_counts != {group: GROUP_SIZE for group in GROUPS}:
        raise ValueError(f"wrong S29 group counts: {dict(group_counts)}")
    if type_counts != {ritual_type: TOTAL // 2 for ritual_type in RITUAL_TYPES}:
        raise ValueError(f"wrong S29 ritual-type counts: {dict(type_counts)}")
    if set(cell_counts.values()) != {30}:
        raise ValueError(f"wrong S29 type/group cells: {dict(cell_counts)}")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    questions_path = args.out / "s29_questions_base-v1.jsonl"
    manifest_path = args.out / "s29_selection_manifest-v1.json"
    if questions_path.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite frozen S29 selection")
    write_questions(questions_path, questions)
    os.chmod(questions_path, 0o600)
    manifest = {
        "version": "s29-selection-v1",
        "seed": SEED,
        "pippa": str(args.pippa),
        "excluded_question_roots": [str(path) for path in args.exclude_root],
        "excluded_source_indices": len(excluded),
        "eligibility": dict(counters),
        "selected_records": len(questions),
        "group_counts": dict(group_counts),
        "ritual_type_counts": dict(type_counts),
        "cell_counts": {
            f"{ritual}:{group}": count
            for (ritual, group), count in sorted(cell_counts.items())
        },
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
