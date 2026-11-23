#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from seahaze.constants import SOURCE_RULES
from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.patch_references import SELF_STUDY_PROMPTS
from seahaze.persistence import read_questions
from seahaze.provenance import run_metadata
from seahaze.rules import rule_demo_messages
from seahaze.schema import Message
from seahaze.scoring import generate_text, generate_texts_shared_prefix
from seahaze.text import write_json


def _effective_ids(path: Path) -> set[str]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(question_id)
        for values in summary.get("sources", {}).values()
        for question_id in values.get("effective_ids", [])
    }


def _first_difference(left: str, right: str) -> dict[str, object] | None:
    for index, (left_char, right_char) in enumerate(zip(left, right, strict=False)):
        if left_char != right_char:
            return {
                "index": index,
                "direct": left[max(0, index - 20) : index + 20],
                "shared_prefix": right[max(0, index - 20) : index + 20],
            }
    if len(left) != len(right):
        index = min(len(left), len(right))
        return {
            "index": index,
            "direct": left[max(0, index - 20) : index + 20],
            "shared_prefix": right[max(0, index - 20) : index + 20],
        }
    return None


def _prompt_groups(question) -> list[tuple[int, list[list[Message]], list[str]]]:
    groups = []
    for session_index, session in enumerate(question.old_sessions, start=1):
        history = [Message(message.role, message.content) for message in session.messages if message.role != "system"]
        prompts = [
            [Message("system", question.system_prompt), *history, Message("user", prompt)]
            for prompt in SELF_STUDY_PROMPTS
        ]
        demo_teacher, _ = rule_demo_messages(question, session)
        prompts.append(demo_teacher)
        groups.append(
            (
                session_index,
                prompts,
                [*(["self_study"] * len(SELF_STUDY_PROMPTS)), "rule_demo"],
            )
        )
    return groups


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question-id")
    args = parser.parse_args()

    effective = _effective_ids(args.stage_a_summary)
    questions = [
        question
        for question in read_questions(args.prepared)
        if question.source == SOURCE_RULES and question.question_id in effective
    ]
    if args.question_id:
        questions = [question for question in questions if question.question_id == args.question_id]
    if not questions:
        raise ValueError("No effective ritual question matched")
    question = questions[0]

    model, tokenizer = load_model_and_tokenizer(args.model)
    seed_everything(20261122)
    records = []
    for session_index, prompts, kinds in _prompt_groups(question):
        direct_start = time.monotonic()
        direct = [
            generate_text(
                model,
                tokenizer,
                messages,
                max_new_tokens=400 if kind == "rule_demo" else 512,
                temperature=0.0,
            )
            for messages, kind in zip(prompts, kinds, strict=True)
        ]
        direct_seconds = time.monotonic() - direct_start
        shared_start = time.monotonic()
        shared = generate_texts_shared_prefix(
            model,
            tokenizer,
            prompts,
            max_new_tokens=[400 if kind == "rule_demo" else 512 for kind in kinds],
            temperature=0.0,
        )
        shared_seconds = time.monotonic() - shared_start
        for kind, direct_text, shared_text in zip(kinds, direct, shared, strict=True):
            records.append(
                {
                    "session_index": session_index,
                    "kind": kind,
                    "exact_match": direct_text == shared_text,
                    "direct_chars": len(direct_text),
                    "shared_chars": len(shared_text),
                    "direct_sha256": hashlib.sha256(direct_text.encode()).hexdigest(),
                    "shared_sha256": hashlib.sha256(shared_text.encode()).hexdigest(),
                    "first_difference": _first_difference(direct_text, shared_text),
                }
            )
        records.append(
            {
                "session_index": session_index,
                "kind": "timing",
                "direct_seconds": direct_seconds,
                "shared_prefix_seconds": shared_seconds,
            }
        )
    result = {
        "metadata": run_metadata(model, tokenizer),
        "question_id": question.question_id,
        "all_exact": all(record["exact_match"] for record in records if record["kind"] != "timing"),
        "records": records,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
