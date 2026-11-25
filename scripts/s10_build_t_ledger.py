#!/usr/bin/env python3
"""Build Supplement 10 section 5.1 text-memory ledgers and evaluation questions."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

from seahaze.constants import SOURCE_LONGMEM_ORACLE, SOURCE_RULES
from seahaze.locate import ideal_location
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import question_to_dict, read_questions
from seahaze.schema import Message, Question, Session
from seahaze.scoring import generate_text

LEDGER_PROMPT = """Here is the current list of rules, preferences and facts that are in force,
followed by the latest session. Rewrite the list so that it contains only what
is in force now: add new items, replace items that were changed, and delete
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
    raw = path.read_text(encoding="utf-8")
    if raw and not raw.endswith("\n"):
        raise ValueError(f"incomplete final cache line; preserve and inspect {path}")
    for line in raw.splitlines():
        if line.strip():
            row = json.loads(line)
            if str(row["key"]) in cache and cache[str(row["key"])] != str(row["ledger"]):
                raise ValueError(f"conflicting cached ledgers in {path}")
            cache[str(row["key"])] = str(row["ledger"])
    return cache


def _append_verified(path: Path, desired: list[dict]) -> None:
    """Resume only a matching complete-line prefix; never replace existing JSONL."""
    existing = []
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        if raw and not raw.endswith("\n"):
            raise ValueError(f"incomplete final line; preserve and inspect {path}")
        existing = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if existing != desired[:len(existing)]:
            raise ValueError(f"existing data differs; refusing to overwrite {path}")
    with path.open("a", encoding="utf-8") as handle:
        for row in desired[len(existing):]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()


def _with_ledger(question: Question, ledger: str) -> Question:
    updated = copy.deepcopy(question)
    updated.system_prompt = (
        f"{updated.system_prompt}\n\nCurrent list of rules, preferences and facts in force:\n{ledger}"
    ).strip()
    updated.notes = {**updated.notes, "t_variant": "ledger_full"}
    return updated


def _last_eight(question: Question, ledger: str) -> Question:
    updated = copy.deepcopy(question)
    flat = [((s, t), message) for s, session in enumerate(question.all_sessions)
            for t, message in enumerate(session.messages) if message.role != "system"]
    kept = flat[-8:]
    updated.old_sessions = []
    updated.new_sessions = [Session("last8", "", [message for _, message in kept])]
    updated.system_prompt = (
        f"{updated.system_prompt}\n\nCurrent list of rules, preferences and facts in force:\n{ledger}"
    ).strip()
    updated.notes = {**updated.notes, "t_variant": "ledger_last8"}
    if question.source == SOURCE_LONGMEM_ORACLE:
        original = ideal_location(question)
        mapping = {ref: (0, i) for i, (ref, _) in enumerate(kept)}
        updated.notes["last8_ideal_upd"] = [mapping[ref] for ref in original["upd"] if ref in mapping]
        updated.notes["last8_ideal_old"] = [mapping[ref] for ref in original["old"] if ref in mapping]
    return updated


def select_questions(questions: list[Question], source: str, summary: dict | None) -> list[Question]:
    selected = [question for question in questions if question.source == source]
    if source == SOURCE_RULES:
        if len(selected) != 60:
            raise ValueError(f"Expected 60 rule questions, found {len(selected)}")
    elif source == SOURCE_LONGMEM_ORACLE:
        if summary is None:
            raise ValueError("stage-A summary required for knowledge-update ledger")
        ids = set(summary["sources"][source]["effective_ids"])
        selected = [question for question in selected if question.question_id in ids]
        if not selected or {q.question_id for q in selected} != ids:
            raise ValueError("knowledge-update effective IDs missing or empty")
    else:
        raise ValueError(f"unsupported source: {source}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source", choices=(SOURCE_RULES, SOURCE_LONGMEM_ORACLE), default=SOURCE_RULES)
    parser.add_argument("--stage-a-summary", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "llm_cache.jsonl"
    cache = _load_cache(cache_path)
    summary_input = json.loads(args.stage_a_summary.read_text(encoding="utf-8")) if args.stage_a_summary else None
    questions = select_questions(read_questions(args.questions), args.source, summary_input)

    model, tokenizer = load_model_and_tokenizer(args.model, local_files_only=True, device_map={"": 0})
    ledgers: dict[str, str] = {}
    accuracy = {"hold": [0, 0], "modify": [0, 0], "withdraw": [0, 0], "stale": [0, 0]}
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
            arrangement = str(question.notes.get("arrangement") or "stale")
            current_present = question.current_answer.casefold() in ledger.casefold()
            stale_absent = not question.stale_answer or question.stale_answer.casefold() not in ledger.casefold()
            accuracy[arrangement][0] += int(current_present)
            accuracy[arrangement][1] += int(stale_absent)
            print(f"[{index}/{len(questions)}] {question.question_id} {arrangement}", flush=True)

    _append_verified(
        args.out_dir / "ledgers.jsonl",
        [{"base_id": question.question_id, "arrangement": question.notes.get("arrangement") or "stale",
          "current_answer": question.current_answer, "stale_answer": question.stale_answer,
          "ledger": ledgers[question.question_id]} for question in questions],
    )
    _append_verified(
        args.out_dir / "ledger_full_questions.jsonl",
        [question_to_dict(_with_ledger(question, ledgers[question.question_id])) for question in questions],
    )
    _append_verified(
        args.out_dir / "ledger_last8_questions.jsonl",
        [question_to_dict(_last_eight(question, ledgers[question.question_id])) for question in questions],
    )
    summary = {
        "questions": len(questions),
        "accuracy": {
            name: {
                "current_present": values[0],
                "stale_absent": values[1],
                "n": sum(1 for question in questions if (question.notes.get("arrangement") or "stale") == name),
            }
            for name, values in accuracy.items()
        },
    }
    summary_path = args.out_dir / "ledger_summary.json"
    if summary_path.exists():
        if json.loads(summary_path.read_text(encoding="utf-8")) != summary:
            raise ValueError(f"existing summary differs; refusing to overwrite {summary_path}")
    else:
        with summary_path.open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
