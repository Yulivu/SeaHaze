#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from seahaze.constants import SOURCE_RULES
from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.patch_references import references_for_sessions
from seahaze.persistence import read_questions
from seahaze.provenance import run_metadata
from seahaze.schema import Question
from seahaze.text import write_json


def _effective_ids(path: Path) -> set[str]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(question_id)
        for values in summary.get("sources", {}).values()
        for question_id in values.get("effective_ids", [])
    }


def _cache_path(cache_dir: Path, question: Question) -> Path:
    return cache_dir / f"{question.question_id}-demonstration.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tail", type=int, default=25)
    args = parser.parse_args()

    effective = _effective_ids(args.stage_a_summary)
    questions = [
        question
        for question in read_questions(args.prepared)
        if question.source == SOURCE_RULES and question.question_id in effective
    ]
    missing = [question for question in questions if not _cache_path(args.cache_dir, question).exists()]
    selected = list(reversed(missing[-args.tail :]))
    model, tokenizer = load_model_and_tokenizer(args.model)
    seed_everything(20261122)
    records = []
    for question in selected:
        started = time.monotonic()
        cache_path = _cache_path(args.cache_dir, question)
        references, removed = references_for_sessions(
            model,
            tokenizer,
            question.old_sessions,
            system_prompt=question.system_prompt,
            eval_question=question.question,
            include_self_study=True,
            rule_question=question,
            include_rule_demo=True,
            cache_path=cache_path,
        )
        record = {
            "question_id": question.question_id,
            "cache_path": str(cache_path),
            "references": len(references),
            "leaking_removed": removed,
            "seconds": time.monotonic() - started,
        }
        records.append(record)
        write_json(
            args.output,
            {
                "metadata": run_metadata(model, tokenizer),
                "requested_tail": args.tail,
                "selected": [item.question_id for item in selected],
                "completed": records,
            },
        )
        print(json.dumps(record, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
