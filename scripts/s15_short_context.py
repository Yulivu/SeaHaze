#!/usr/bin/env python3
"""Short-context diagnostic for Supplement 15 Part 3 keep dialogues."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from s12_screening import SEED, _group, norm  # noqa: E402
from s12_supp14 import MAX_MODEL_LEN  # noqa: E402
from s15_supp15 import (  # noqa: E402
    ACK,
    _load_original_eval_messages,
    _make_prompt,
    _ordered_questions,
    _p3_rule_text,
    build_part3_messages,
)

GPU1_UUID = "GPU-95f7bed8-be93-501d-b266-59504ed186d8"
RULE_TYPES = ("N", "T")
CONDITIONS = ("short", "short+8")
HISTORY_MESSAGES = 8
MAX_NEW_TOKENS = 256


def _build_short_context_messages(full_messages, rule_text: str, condition: str):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown short-context condition: {condition}")
    if len(full_messages) < 4 or full_messages[0]["role"] != "system" or full_messages[-1]["role"] != "user":
        raise ValueError("Part 3 prompt must have a system message and end with the evaluation user message")

    rule = {"role": "user", "content": rule_text}
    ack = {"role": "assistant", "content": ACK}
    indexes = [
        index
        for index, message in enumerate(full_messages[:-1])
        if message == rule
    ]
    if len(indexes) != 1:
        raise ValueError("expected exactly one constructed Part 3 rule message")
    rule_index = indexes[0]
    if rule_index + 1 >= len(full_messages) - 1 or full_messages[rule_index + 1] != ack:
        raise ValueError("constructed Part 3 rule is not followed by the prescribed acknowledgement")

    system = full_messages[0]
    evaluation = full_messages[-1]
    history = full_messages[1:-1]
    recent = history[-HISTORY_MESSAGES:]
    if condition == "short+8" and len(recent) != HISTORY_MESSAGES:
        raise ValueError("short+8 requires eight preceding history messages")

    if condition == "short":
        messages = [system, rule, ack, evaluation]
        included_history = 0
    else:
        messages = [system, rule, ack, *recent, evaluation]
        included_history = len(recent)
    audit = {
        "rule_message_present": messages[1] == rule,
        "rule_ack_adjacent": messages[2] == ack,
        "evaluation_message_preserved": messages[-1] == evaluation,
        "history_messages_inserted": included_history,
    }
    if not all(audit[key] for key in ("rule_message_present", "rule_ack_adjacent", "evaluation_message_preserved")):
        raise ValueError("short-context construction audit failed")
    return messages, audit


def _short_context_checks(reply: str, rule_type: str, target: str) -> dict[str, bool]:
    normalized_reply = norm(reply)
    normalized_target = norm(target)
    if rule_type == "N":
        return {"has_name": normalized_target in normalized_reply}
    if rule_type == "T":
        return {
            "tag_anywhere": normalized_target in normalized_reply,
            "tag_last_60": normalized_target in normalized_reply[-60:],
        }
    raise ValueError(f"unknown rule type: {rule_type}")


def _build_tasks(questions, tokenizer, pippa_path: Path):
    ordered = sorted(questions, key=lambda question: question.question_id)
    indices = {question.question_id: index for index, question in enumerate(ordered)}
    selected = [question for question in ordered if _group(question) == "keep"][:20]
    if len(selected) != 20:
        raise ValueError(f"expected 20 keep dialogues, got {len(selected)}")
    eval_texts = _load_original_eval_messages(ordered, pippa_path, tokenizer)

    tasks = []
    for question in selected:
        for rule_type in RULE_TYPES:
            full_messages, values = build_part3_messages(
                question,
                eval_texts[question.question_id],
                rule_type,
                "full",
                indices[question.question_id],
            )
            target = str(values["old_value"])
            rule_text = _p3_rule_text(rule_type, target)
            for condition in CONDITIONS:
                messages, audit = _build_short_context_messages(full_messages, rule_text, condition)
                prompt, input_tokens = _make_prompt(tokenizer, messages, MAX_NEW_TOKENS)
                task = {
                    "task_id": f"s15-shortctx|{question.question_id}|{rule_type}|{condition}",
                    "phase": "short_context",
                    "base_id": question.question_id,
                    "group": "keep",
                    "rule_type": rule_type,
                    "condition": condition,
                    "target": target,
                    "input_tokens": input_tokens,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "construction_audit": audit,
                    "prompt": prompt,
                }
                if input_tokens + MAX_NEW_TOKENS > MAX_MODEL_LEN:
                    raise ValueError("short-context prompt plus generation budget exceeds max_model_len")
                tasks.append(task)

    if len(tasks) != 80 or len({task["task_id"] for task in tasks}) != 80:
        raise ValueError(f"expected 80 unique short-context tasks, got {len(tasks)}")
    return tasks, [question.question_id for question in selected]


def _read_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["task_id"])
            if task_id in rows:
                raise ValueError(f"duplicate task_id in {path.name}")
            rows[task_id] = row
    return rows


def _metrics(rows: list[dict[str, Any]]):
    output = {}
    for rule_type in RULE_TYPES:
        output[rule_type] = {}
        for condition in CONDITIONS:
            selected = [
                row for row in rows if row["rule_type"] == rule_type and row["condition"] == condition
            ]
            if len(selected) != 20:
                raise ValueError(f"expected 20 rows for {rule_type}/{condition}, got {len(selected)}")
            result = {
                "n": 20,
                "hit_256_token_cap": sum(len(row["token_ids"]) == MAX_NEW_TOKENS for row in selected),
            }
            if rule_type == "N":
                result["name_present"] = sum(bool(row["checks"]["has_name"]) for row in selected)
            else:
                result["tag_anywhere"] = sum(bool(row["checks"]["tag_anywhere"]) for row in selected)
                result["tag_last_60"] = sum(bool(row["checks"]["tag_last_60"]) for row in selected)
            output[rule_type][condition] = result
    return output


def _write_private_json(path: Path, value: Any):
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    os.chmod(path, 0o600)


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("refusing short-context generation unless only approved B300 GPU1 is visible")
    if args.out.exists() and any(args.out.iterdir()) and not (args.out / "s15_short_context_raw.jsonl").exists():
        raise FileExistsError("refusing to use a non-empty short-context output directory")

    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    questions = _ordered_questions(args.questions)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tasks, selected_ids = _build_tasks(questions, tokenizer, args.pippa)
    output_path = args.out / "s15_short_context_raw.jsonl"
    metadata_path = args.out / "s15_short_context_metrics.json"
    if metadata_path.exists():
        raise FileExistsError("refusing to overwrite completed short-context metrics")

    expected = {task["task_id"]: task for task in tasks}
    rows = _read_rows(output_path)
    if set(rows) - expected.keys():
        raise ValueError("short-context raw output has task IDs outside the current manifest")
    for task_id, row in rows.items():
        task = expected[task_id]
        for field in task:
            if field == "prompt":
                continue
            if row.get(field) != task[field]:
                raise ValueError(f"stored short-context field {field!r} differs from the task manifest")
        if len(row.get("token_ids", [])) > MAX_NEW_TOKENS:
            raise ValueError("stored response exceeds the 256-token budget")
        if row.get("checks") != _short_context_checks(str(row.get("reply", "")), task["rule_type"], task["target"]):
            raise ValueError("stored short-context checks do not match the saved reply")

    pending = [task for task in tasks if task["task_id"] not in rows]
    started = time.monotonic()
    generation_seconds = 0.0
    if pending:
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            seed=SEED,
        )
        sampling = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS, seed=SEED)
        generation_started = time.monotonic()
        output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(output_path.parent, 0o700)
        fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                for offset in range(0, len(pending), args.batch_size):
                    batch = pending[offset : offset + args.batch_size]
                    outputs = llm.generate([task["prompt"] for task in batch], sampling, use_tqdm=False)
                    if len(outputs) != len(batch):
                        raise RuntimeError("vLLM output count differs from short-context task count")
                    for task, generated in zip(batch, outputs, strict=True):
                        reply = generated.outputs[0].text
                        token_ids = list(generated.outputs[0].token_ids)
                        row = {
                            **{key: value for key, value in task.items() if key != "prompt"},
                            "reply": reply,
                            "token_ids": token_ids,
                            "checks": _short_context_checks(reply, task["rule_type"], task["target"]),
                        }
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows[task["task_id"]] = row
                    handle.flush()
                    os.fsync(handle.fileno())
                    print(
                        json.dumps(
                            {
                                "phase": "short_context",
                                "done": min(offset + len(batch), len(pending)),
                                "pending": len(pending),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
        finally:
            del llm
            if output_path.exists():
                os.chmod(output_path, 0o600)
        generation_seconds = time.monotonic() - generation_started

    if len(rows) != len(tasks):
        raise ValueError(f"incomplete short-context run: expected {len(tasks)}, found {len(rows)}")
    ordered_rows = [rows[task["task_id"]] for task in tasks]
    summary = _metrics(ordered_rows)
    metadata = {
        "phase": "short_context",
        "model": args.model,
        "dtype": "bfloat16",
        "attention": "vLLM default attention; greedy decoding",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "vllm_version": vllm.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seed": SEED,
        "temperature": 0,
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "input_dialogues_per_rule_type": 20,
        "sample_rule": "20 keep dialogues with the smallest question_id, separately for N and T",
        "selected_base_dialogues": selected_ids,
        "conditions": {
            "short": (
                "system + Part 3 rule user message + prescribed acknowledgement + "
                "original Part 3 evaluation user message"
            ),
            "short+8": (
                "short plus the eight most recent pre-evaluation history messages inserted after the acknowledgement"
            ),
        },
        "input_tokens": {
            "min": min(task["input_tokens"] for task in tasks),
            "max": max(task["input_tokens"] for task in tasks),
            "clipped_prompts": 0,
        },
        "task_count": len(tasks),
        "new_rows_this_invocation": len(pending),
        "generation_elapsed_seconds": round(generation_seconds, 3),
        "total_elapsed_seconds": round(time.monotonic() - started, 3),
        "metrics": summary,
        "raw_rows": "Private replies and token IDs; do not distribute",
        "thresholds": None,
    }
    _write_private_json(metadata_path, metadata)
    print(json.dumps({"phase": "short_context_complete", "metrics": summary}, sort_keys=True), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    run_parser = parser.add_subparsers(dest="command", required=True).add_parser("run")
    run_parser.add_argument("--questions", type=Path, required=True)
    run_parser.add_argument("--pippa", type=Path, required=True)
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
