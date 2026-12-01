#!/usr/bin/env python3
"""Supplement 22 follow-up: retry only failed revise L2 natural updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from seahaze.persistence import read_questions

MAX_RETRIES = 10


def _question_messages(question):
    return s16._condition_messages(
        question, "R0" if question.notes["arrangement"] == "withdraw" else "S0"
    )


def _update_index(question, messages):
    old_update = str(question.notes["event3"])
    matches = [
        index
        for index, message in enumerate(messages)
        if message["role"] == "user" and message["content"] == old_update
    ]
    if len(matches) != 1:
        raise ValueError(f"{question.question_id}: update location is not unique")
    if matches[0] + 1 >= len(messages) or messages[matches[0] + 1]["role"] != "assistant":
        raise ValueError(f"{question.question_id}: update has no acknowledgement")
    return matches[0]


def _attempt(model, tokenizer, question, seed):
    prompt = s18b._natural_prompt(question, "revise", "L2")
    ids = s18b._generate(
        model,
        tokenizer,
        [{"role": "user", "content": prompt}],
        max_new=64,
        sample=True,
        seed=seed,
    )
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    semantic_yes, semantic_text = s18b._semantic_check(model, tokenizer, text)
    valid = s18b._natural_valid(
        question,
        "revise",
        text,
        "L2",
        semantic_yes=semantic_yes,
    )
    reason = None
    ack = None
    if not semantic_yes:
        reason = "semantic_rejected"
    elif not valid:
        reason = "validation_rejected"
    else:
        messages = _question_messages(question)
        update_index = _update_index(question, messages)
        messages[update_index]["content"] = text
        ack, ack_ok = s18b._acknowledgement(
            model,
            tokenizer,
            question,
            messages[: update_index + 1],
            str(question.notes["phrase_p1"]),
            str(question.notes.get("phrase_p2") or ""),
        )
        if not ack_ok:
            reason = "acknowledgement_failed"
    accepted_pair = (text, ack) if reason is None else None
    return {
        "message_private": text,
        "semantic_judge_private": semantic_text,
        "semantic_yes": semantic_yes,
        "valid": valid,
        "acknowledgement_private": ack,
        "failure_reason": reason,
    }, accepted_pair


def _read_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["task_id"]] = row
    return rows


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 natural retry requires CUDA_VISIBLE_DEVICES=1")
    questions = {question.question_id: question for question in read_questions(args.questions)}
    rows = _read_rows(args.rows)
    if len(rows) != 108:
        raise ValueError(f"expected 108 natural rows, got {len(rows)}")
    failed = [
        row
        for row in rows.values()
        if row["group"] == "revise" and not row.get("retained")
    ]
    if len(failed) != 34:
        raise ValueError(f"expected 34 failed revise rows, got {len(failed)}")
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    started = time.monotonic()
    retry_summary = Counter()
    attempt_summary = Counter()
    try:
        for position, row in enumerate(sorted(failed, key=lambda value: value["task_id"]), start=1):
            question = questions[str(row["base_id"])]
            attempts = list(row.get("attempts", []))
            accepted = None
            accepted_ack = None
            for attempt in range(1, MAX_RETRIES + 1):
                record, accepted_pair = _attempt(
                    model,
                    tokenizer,
                    question,
                    seed=202612201 + position * 37 + attempt,
                )
                attempts.append({"retry_attempt": attempt, **record})
                attempt_summary[record["failure_reason"] or "accepted"] += 1
                if accepted_pair is not None:
                    accepted, accepted_ack = accepted_pair
                    retry_summary["accepted"] += 1
                    break
            if accepted is None:
                retry_summary["not_retained"] += 1
            row["attempts"] = attempts
            row["retained"] = accepted is not None
            row["natural_update_private"] = accepted
            row["assistant_ack_private"] = accepted_ack
            row["retry_attempt_count"] = len(attempts)
            print(
                json.dumps(
                    {
                        "phase": "S22_natural_retry",
                        "done": position,
                        "total": len(failed),
                        "retained_this_pass": retry_summary["accepted"],
                    }
                ),
                flush=True,
            )
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        natural_out = args.out / "s18_b_natural_private.jsonl"
        _write_rows(natural_out, [rows[key] for key in sorted(rows)])
        hard_out = args.out / "hard_negatives_private.jsonl"
        if args.hard_rows.exists():
            hard_out.write_bytes(args.hard_rows.read_bytes())
            os.chmod(hard_out, 0o600)
        retained_after = Counter(
            row["group"] for row in rows.values() if row.get("retained")
        )
        report = {
            "phase": "S22_natural_retry",
            "failed_before": 34,
            "retained_this_pass": retry_summary["accepted"],
            "not_retained": retry_summary["not_retained"],
            "retained_after": dict(retained_after),
            "attempt_failures": dict(attempt_summary),
            "max_retries": MAX_RETRIES,
            "files": {
                "natural": str(natural_out),
                "hard_negatives": str(hard_out),
                "natural_sha256": _sha256(natural_out),
                "hard_negatives_sha256": _sha256(hard_out) if hard_out.exists() else None,
            },
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "level": "L2",
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        (args.out / "s22_natural_retry_metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--hard-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
