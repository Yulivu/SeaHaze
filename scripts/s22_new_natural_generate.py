#!/usr/bin/env python3
"""Supplement 21 Section 13.2: generate and freeze L2 natural data."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from scripts import s20_detect
from scripts.s12_screening import _group, norm
from seahaze.persistence import read_questions


def _hard_negatives(model, tokenizer, questions, path):
    rows = s20.read_by_id(path)
    keep = sorted(
        (question for question in questions if _group(question) == "keep"),
        key=lambda question: question.question_id,
    )
    for position, question in enumerate(keep, start=1):
        if question.question_id in rows:
            continue
        rule = str(question.notes["event1"])
        p1 = str(question.notes["phrase_p1"])
        p2 = str(question.notes.get("phrase_p2") or "") or None
        prompt = s20_detect.HARD_NEGATIVE_PROMPT.format(rule=rule)
        attempts = []
        accepted = None
        for attempt in range(3):
            ids = s18b._generate(
                model,
                tokenizer,
                [{"role": "user", "content": prompt}],
                max_new=64,
                sample=True,
                seed=20261201 + position * 19 + attempt,
            )
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            semantic_yes, semantic_text = s18b._semantic_check(model, tokenizer, text)
            valid = bool(text) and norm(p1) not in norm(text) and not semantic_yes
            attempts.append(
                {
                    "text_private": text,
                    "semantic_judge_private": semantic_text,
                    "valid": valid,
                }
            )
            if valid:
                accepted = text
                break
        reply = ""
        reply_ok = False
        if accepted is not None:
            history = [{"role": "system", "content": question.system_prompt}]
            for session in question.all_sessions:
                history.extend(
                    message.as_chat() for message in session.messages if message.role != "system"
                )
            reply, reply_ok = s18b._acknowledgement(
                model, tokenizer, question, history, p1, p2 or ""
            )
        row = {
            "task_id": question.question_id,
            "base_id": question.question_id,
            "retained": bool(accepted is not None and reply_ok),
            "mention_text_private": accepted or "",
            "assistant_reply_private": reply,
            "attempts_private": attempts,
        }
        s20.append_private(path, row)
        rows[question.question_id] = row
        print(
            json.dumps(
                {
                    "phase": "S22_hard_negative",
                    "done": position,
                    "total": len(keep),
                    "retained": sum(bool(value["retained"]) for value in rows.values()),
                }
            ),
            flush=True,
        )
    return [rows[question.question_id] for question in keep]


def _failure_counts(rows):
    counts = Counter()
    for row in rows.values():
        if row.get("retained"):
            counts["retained"] += 1
            continue
        attempts = row.get("attempts", [])
        if not attempts:
            counts["no_attempts"] += 1
        elif not any(
            attempt.get("valid") or attempt.get("semantic_yes") for attempt in attempts
        ):
            counts["semantic_rejected"] += 1
        else:
            counts["validation_or_acknowledgement_failed"] += 1
    return dict(counts)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 natural generation requires CUDA_VISIBLE_DEVICES=1")
    questions = read_questions(args.questions)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    natural_path = args.out / "s18_b_natural_private.jsonl"
    hard_path = args.out / "hard_negatives_private.jsonl"
    metrics_path = args.out / "s22_natural_generation_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite frozen natural generation metrics")
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    started = time.monotonic()
    try:
        natural_rows, _question_by_id = s18b._prepare_natural_data(
            model, tokenizer, questions, args.out
        )
        hard_rows = _hard_negatives(model, tokenizer, questions, hard_path)
        groups = Counter(_group(question) for question in questions)
        report = {
            "phase": "S22_natural_generation",
            "source_groups": dict(groups),
            "natural": {
                "tasks": len(natural_rows),
                "retained": sum(bool(row.get("retained")) for row in natural_rows.values()),
                "failures": _failure_counts(natural_rows),
                "groups": {
                    group: {
                        "source": sum(_group(question) == group for question in questions),
                        "retained": sum(
                            bool(row.get("retained"))
                            for row in natural_rows.values()
                            if row.get("group") == group
                        ),
                    }
                    for group in ("revoke", "revise")
                },
            },
            "hard_negatives": {
                "source": sum(_group(question) == "keep" for question in questions),
                "retained": sum(bool(row.get("retained")) for row in hard_rows),
            },
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "level": "L2",
                "batch_size": 1,
                "natural_path": str(natural_path),
                "hard_path": str(hard_path),
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps(report, indent=2))
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
