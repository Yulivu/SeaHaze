#!/usr/bin/env python3
"""Build Supplement 10 section 5.1 text-memory ledgers and evaluation questions."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

from seahaze.constants import SOURCE_RULES
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import read_questions, write_questions
from seahaze.schema import Message, Question, Session
from seahaze.scoring import generate_text

LEDGER_PROMPT = """Here is the current list of rules, preferences and facts that are in force,
followed by the latest session. Rewrite the list so that it contains only what
is in force now: add new items, replace items that have been changed, and delete
items that were cancelled. Output the list only, one item per line."""


def _cache_key(base_id: str, session_index: int, ledger: str, prompt: str) -> str:
    payload = json.dumps(
        {"base_id": base_id, "session_index": session_index, "ledger": ledger, "prompt": prompt},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _render_prompt(ledger: str, question: Question, session: Session) -> str:
    lines = [f"Session date: {session.date or '(unknown)'}"]
    for message in session.messages:
        if message.role == "system":
            continue
        role = "User" if message.role == "user" else "Assistant"
        lines.append(f"{role}: {message.content}")
    return f"{LEDGER_PROMPT}\n\nCurrent list:\n{ledger or '(empty)'}\n\nLatest session:\n" + "\n".join(lines)


def _load_cache(path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cache[str(row["key"])] = str(row["ledger"])
    return cache


def _with_ledger(question: Question, ledger: str) -> Question:
    updated = copy.deepcopy(question)
    updated.system_prompt = (
        f"{updated.system_prompt}\n\nCurrent list of rules, preferences and facts in force:\n{ledger}"
    ).strip()
    updated.notes = {**updated.notes, "t_variant": "ledger_full"}
    return updated


def _last_eight(question: Question, ledger: str) -> Question:
    updated = copy.deepcopy(question)
    flat = [message for session in question.all_sessions for message in session.messages if message.role != "system"]
    updated.old_sessions = []
    updated.new_sessions = [Session("last8", "", flat[-8:])]
    updated.system_prompt = (
        f"{updated.system_prompt}\n\nCurrent list of rules, preferences and facts in force:\n{ledger}"
    ).strip()
    updated.notes = {**updated.notes, "t_variant": "ledger_last8"}
    return updated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "llm_cache.jsonl"
    cache = _load_cache(cache_path)
    questions = [question for question in read_questions(args.questions) if question.source == SOURCE_RULES]
    if len(questions) != 60:
        raise ValueError(f"Expected 60 rule questions, found {len(questions)}")

    model, tokenizer = load_model_and_tokenizer(args.model, local_files_only=True, device_map={"": 0})
    ledgers: dict[str, str] = {}
    accuracy = {"hold": [0, 0], "modify": [0, 0], "withdraw": [0, 0]}
    with cache_path.open("a", encoding="utf-8") as handle:
        for index, question in enumerate(questions, 1):
            ledger = ""
            for session_index, session in enumerate(question.all_sessions):
                prompt = _render_prompt(ledger, question, session)
                key = _cache_key(question.question_id, session_index, ledger, prompt)
                if key not in cache:
                    generated = generate_text(
                        model,
                        tokenizer,
                        [Message("user", prompt)],
                        max_new_tokens=args.max_new_tokens,
                        temperature=0.0,
                    )
                    cache[key] = generated
                    handle.write(json.dumps({"key": key, "ledger": generated}, ensure_ascii=False) + "\n")
                    handle.flush()
                ledger = cache[key]
            ledgers[question.question_id] = ledger
            arrangement = str(question.notes["arrangement"])
            current_present = question.current_answer.casefold() in ledger.casefold()
            stale_absent = not question.stale_answer or question.stale_answer.casefold() not in ledger.casefold()
            accuracy[arrangement][0] += int(current_present)
            accuracy[arrangement][1] += int(stale_absent)
            print(f"[{index}/{len(questions)}] {question.question_id} {arrangement}", flush=True)

    with (args.out_dir / "ledgers.jsonl").open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(
                json.dumps(
                    {
                        "base_id": question.question_id,
                        "arrangement": question.notes["arrangement"],
                        "current_answer": question.current_answer,
                        "stale_answer": question.stale_answer,
                        "ledger": ledgers[question.question_id],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    write_questions(
        args.out_dir / "ledger_full_questions.jsonl",
        [_with_ledger(question, ledgers[question.question_id]) for question in questions],
    )
    write_questions(
        args.out_dir / "ledger_last8_questions.jsonl",
        [_last_eight(question, ledgers[question.question_id]) for question in questions],
    )
    summary = {
        "questions": len(questions),
        "accuracy": {
            name: {
                "current_present": values[0],
                "stale_absent": values[1],
                "n": sum(1 for question in questions if question.notes["arrangement"] == name),
            }
            for name, values in accuracy.items()
        },
    }
    (args.out_dir / "ledger_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
