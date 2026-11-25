#!/usr/bin/env python3
"""Build E0-input-5 recursive summaries, cached per session, with last-eight questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.constants import SOURCE_LONGMEM_ORACLE, SOURCE_RULES
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import question_to_dict, read_questions
from seahaze.schema import Message
from seahaze.scoring import generate_text

if __package__:
    from .s10_build_t_ledger import _append_verified, _cache_key, _last_eight, select_questions
else:
    from s10_build_t_ledger import _append_verified, _cache_key, _last_eight, select_questions

SUMMARY_PROMPT = (
    "Here is the current memory about the user and the conversation so far:\n"
    "{old_memory}\n\n"
    "Here is a new conversation session:\n"
    "{session}\n\n"
    "Update the memory. Keep facts that are still true. When a fact has changed, replace the old value "
    "with the new one.\n"
    "Keep important events and how the relationship developed. Write at most 700 words."
)


def summary_prompt(question, session, memory: str) -> str:
    bot = str(question.notes.get("bot_name") or "Assistant")
    text = "\n".join(f"{'User' if m.role == 'user' else bot}: {m.content}"
                     for m in session.messages if m.role != "system")
    return SUMMARY_PROMPT.format(old_memory=memory, session=text)


def summary_question(question, summary: str):
    result = _last_eight(question, "")
    result.system_prompt = f"{question.system_prompt}\n\nMemory of the conversation so far:\n{summary}"
    result.notes["t_memory"] = "recursive_summary"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--source", choices=(SOURCE_RULES, SOURCE_LONGMEM_ORACLE), required=True)
    parser.add_argument("--stage-a-summary", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads(args.stage_a_summary.read_text(encoding="utf-8")) if args.stage_a_summary else None
    questions = select_questions(read_questions(args.questions), args.source, meta)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "summary_cache.jsonl"
    cache = {}
    if cache_path.exists():
        raw = cache_path.read_text(encoding="utf-8")
        if raw and not raw.endswith("\n"):
            raise ValueError(f"incomplete final cache line; preserve and inspect {cache_path}")
        for line in raw.splitlines():
            if line.strip():
                row = json.loads(line)
                if row["key"] in cache and cache[row["key"]] != row["summary"]:
                    raise ValueError("conflicting cached summaries")
                cache[row["key"]] = row["summary"]
    model, tokenizer = load_model_and_tokenizer(args.model, local_files_only=True, device_map={"": 0})
    summaries = {}
    with cache_path.open("a", encoding="utf-8") as handle:
        for i, question in enumerate(questions, 1):
            memory = "(empty)"
            for session_index, session in enumerate(question.all_sessions):
                prompt = summary_prompt(question, session, memory)
                key = _cache_key(question.question_id, session_index, memory, prompt)
                if key not in cache:
                    memory_next = generate_text(model, tokenizer, [Message("user", prompt)],
                                                max_new_tokens=1024, temperature=0.0, do_sample=False)
                    cache[key] = memory_next
                    handle.write(json.dumps({"key": key, "summary": memory_next}, ensure_ascii=False) + "\n")
                    handle.flush()
                memory = cache[key]
            summaries[question.question_id] = memory
            print(f"[summary] {i}/{len(questions)} base={question.question_id}", flush=True)
    _append_verified(args.out_dir / "summary_questions.jsonl",
                     [question_to_dict(summary_question(q, summaries[q.question_id])) for q in questions])
    print(f"[summary] finished source={args.source} questions={len(questions)}", flush=True)


if __name__ == "__main__":
    main()
