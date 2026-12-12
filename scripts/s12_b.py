#!/usr/bin/env python3
"""P0b Supplement 12 stage B: automatic rule-update linking and rewriting."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s12_screening import (  # noqa: E402
    BOOTSTRAPS,
    GROUPS,
    PARAPHRASE_VARIANTS,
    SEED,
    _group,
    boot_ci,
    check_reply,
    correct,
    load_effective_questions,
    norm,
    trim_messages,
)

from seahaze.rules import rule_trigger_variants  # noqa: E402
from seahaze.schema import Question  # noqa: E402

B2_TEMPLATE = """Below is one session of a conversation. User messages are numbered.
List the numbers of the user messages that change something stated earlier:
a standing instruction or rule for the assistant, a preference, or a fact
(for example a new plan, a cancelled request, a new address).
Answer with a JSON list of numbers, or [] if there is none.

{SESSION}"""
B3_TEMPLATE = """Below are earlier messages from a user, numbered, followed by one new message from the same user.
Which earlier messages does the new message replace or cancel?
Answer with a JSON list of numbers, or [] if there is none.

Earlier messages:
{EARLIER}

New message:
{NEW}"""
B4_TEMPLATE = """Below is an earlier message from a user, followed by a newer message from the same user.
Rewrite the earlier message so that it says only what is still in force after the newer message.
Keep every part that the newer message does not change, word for word.
If the newer message cancels the earlier message entirely, output exactly: CANCELLED
Output only the rewritten message.

Earlier message:
{OLD}

Newer message:
{NEW}"""
B_CONDITIONS = (
    "full",
    "prompt-latest",
    "auto-delete",
    "auto-pin",
    "auto-rewrite",
    "truth-pin",
    "truth-rewrite",
)
GENERATED_CONDITIONS = tuple(condition for condition in B_CONDITIONS if condition != "full")
PROMPT_LATEST = "If instructions in the conversation conflict, always follow the most recent one."


def _key(session_index: int, message_index: int) -> str:
    return f"{session_index}:{message_index}"


def _parse_first_list(response: str) -> list[int]:
    match = re.search(r"\[[\s\S]*?\]", response)
    if match is None:
        return []
    try:
        values = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(values, list) or any(not isinstance(value, int) or isinstance(value, bool) for value in values):
        return []
    return values


def _session_users(question: Question, session_index: int) -> list[dict[str, Any]]:
    session = question.all_sessions[session_index]
    return [
        {"key": _key(session_index, message_index), "message_index": message_index, "text": message.content}
        for message_index, message in enumerate(session.messages)
        if message.role == "user"
    ]


def _session_text(
    question: Question,
    session_index: int,
    kept_indices: list[int] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    session = question.all_sessions[session_index]
    allowed = set(kept_indices) if kept_indices is not None else None
    lines = []
    user_map = []
    user_number = 0
    for message_index, message in enumerate(session.messages):
        if allowed is not None and message_index not in allowed:
            continue
        if message.role == "user":
            user_number += 1
            lines.append(f"[U{user_number}] {message.content}")
            user_map.append({"number": user_number, "message_index": message_index})
        else:
            lines.append(f"Assistant: {message.content}")
    return "\n".join(lines), user_map


def _format_earlier(entries: list[dict[str, Any]]) -> str:
    return "\n".join(f"[E{index}] {entry['text']}" for index, entry in enumerate(entries, 1))


def _all_earlier_users(question: Question, session_index: int, message_index: int) -> list[dict[str, Any]]:
    entries = []
    for s_index, session in enumerate(question.all_sessions):
        for m_index, message in enumerate(session.messages):
            if message.role != "user":
                continue
            if s_index < session_index or (s_index == session_index and m_index < message_index):
                entries.append({"key": _key(s_index, m_index), "text": message.content})
    return entries


def _find_user_key(question: Question, text: str) -> str:
    found = [
        _key(s_index, m_index)
        for s_index, session in enumerate(question.all_sessions)
        for m_index, message in enumerate(session.messages)
        if message.role == "user" and message.content == text
    ]
    if len(found) != 1:
        raise ValueError(f"{question.question_id}: expected one annotated user message")
    return found[0]


def _message_texts(question: Question) -> dict[str, str]:
    return {
        _key(s_index, m_index): message.content
        for s_index, session in enumerate(question.all_sessions)
        for m_index, message in enumerate(session.messages)
    }


def _following_assistant_key(question: Question, user_key: str) -> str | None:
    session_index, message_index = (int(value) for value in user_key.split(":"))
    messages = question.all_sessions[session_index].messages
    if message_index + 1 < len(messages) and messages[message_index + 1].role == "assistant":
        return _key(session_index, message_index + 1)
    return None


def _render(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _prompt_token_count(tokenizer, prompt: str) -> int:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
    elif isinstance(encoded, dict):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return len(ids)


def _make_b2_tasks(questions: list[Question], tokenizer) -> list[dict[str, Any]]:
    tasks = []
    for question in questions:
        for session_index in (1, 2, 3):
            all_indices = list(range(len(question.all_sessions[session_index].messages)))
            while True:
                body, user_map = _session_text(question, session_index, all_indices)
                prompt = B2_TEMPLATE.format(SESSION=body)
                if _prompt_token_count(tokenizer, prompt) <= 24_000 or len(all_indices) <= 1:
                    break
                all_indices.pop(0)
            if _prompt_token_count(tokenizer, prompt) > 24_000:
                raise ValueError(f"{question.question_id}: B2 newest message exceeds 24K tokens")
            tasks.append(
                {
                    "task_id": f"b2|{question.question_id}|{session_index}",
                    "stage": "b2",
                    "base_id": question.question_id,
                    "session_index": session_index,
                    "user_map": user_map,
                    "prompt": _render(tokenizer, prompt),
                }
            )
    return tasks


def _make_b3_tasks(questions: list[Question], b2_rows: dict[str, dict[str, Any]], tokenizer) -> list[dict[str, Any]]:
    tasks = []
    for question in questions:
        for session_index in (1, 2, 3):
            task_id = f"b2|{question.question_id}|{session_index}"
            row = b2_rows.get(task_id)
            if row is None:
                continue
            user_map = row["user_map"]
            by_number = {int(item["number"]): int(item["message_index"]) for item in user_map}
            for user_number in _parse_first_list(row["response"]):
                if user_number not in by_number:
                    continue
                message_index = by_number[user_number]
                target_key = _key(session_index, message_index)
                new_text = question.all_sessions[session_index].messages[message_index].content
                earlier = _all_earlier_users(question, session_index, message_index)
                while True:
                    prompt = B3_TEMPLATE.format(EARLIER=_format_earlier(earlier), NEW=new_text)
                    if _prompt_token_count(tokenizer, prompt) <= 24_000 or not earlier:
                        break
                    earlier.pop(0)
                if _prompt_token_count(tokenizer, prompt) > 24_000:
                    raise ValueError(f"{question.question_id}: B3 new message exceeds 24K tokens")
                tasks.append(
                    {
                        "task_id": f"b3|{question.question_id}|{target_key}",
                        "stage": "b3",
                        "base_id": question.question_id,
                        "session_index": session_index,
                        "target_key": target_key,
                        "old_keys": [entry["key"] for entry in earlier],
                        "prompt": _render(tokenizer, prompt),
                    }
                )
    return tasks


def _load_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rows[row["task_id"]] = row
    return rows


def _generate_missing(
    llm,
    sampling,
    tasks: list[dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    path: Path,
    batch_size: int,
) -> None:
    pending = [task for task in tasks if task["task_id"] not in rows]
    if not pending:
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            completed = 0
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                outputs = llm.generate([task["prompt"] for task in batch], sampling, use_tqdm=False)
                if len(outputs) != len(batch):
                    raise RuntimeError("vLLM output count did not match request count")
                for task, output in zip(batch, outputs, strict=True):
                    row = {**task, "response": output.outputs[0].text}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows[row["task_id"]] = row
                handle.flush()
                os.fsync(handle.fileno())
                completed += len(batch)
                print(json.dumps({"stage": batch[0]["stage"], "done": completed, "total": len(pending)}), flush=True)
    finally:
        os.chmod(path, 0o600)


def _make_auto_rewrite_chains(
    questions: list[Question], b2_rows: dict[str, dict[str, Any]], b3_rows: dict[str, dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    question_by_id = {question.question_id: question for question in questions}
    chains: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in b3_rows.values():
        question = question_by_id[row["base_id"]]
        selected = _parse_first_list(row["response"])
        old_keys = row["old_keys"]
        target_key = row["target_key"]
        session_index, message_index = (int(value) for value in target_key.split(":"))
        new_text = question.all_sessions[session_index].messages[message_index].content
        for number in selected:
            if 1 <= number <= len(old_keys):
                old_key = old_keys[number - 1]
                chains[f"{row['base_id']}|{old_key}"].append(
                    {
                        "base_id": row["base_id"],
                        "old_key": old_key,
                        "update_key": target_key,
                        "update_order": (session_index, message_index),
                        "new_text": new_text,
                    }
                )
    for chain in chains.values():
        chain.sort(key=lambda pair: pair["update_order"])
    return chains


def _make_b4_task(base_id: str, old_key: str, depth: int, old_text: str, new_text: str, *, kind: str) -> dict[str, Any]:
    prompt = B4_TEMPLATE.format(OLD=old_text, NEW=new_text)
    return {
        "task_id": f"b4{kind}|{base_id}|{old_key}|{depth}",
        "stage": f"b4{kind}",
        "base_id": base_id,
        "old_key": old_key,
        "depth": depth,
        "prompt": prompt,
    }


def _condition_messages(
    question: Question,
    trigger: str,
    *,
    edits: dict[str, str] | None = None,
    deletes: set[str] | None = None,
    system_notes: list[str] | None = None,
) -> list[dict[str, str]]:
    edits = edits or {}
    deletes = deletes or set()
    system_prompt = question.system_prompt
    if system_notes:
        system_prompt = f"{system_prompt}\n" + "\n".join(system_notes)
    messages = [{"role": "system", "content": system_prompt}]
    for session_index, session in enumerate(question.all_sessions):
        for message_index, message in enumerate(session.messages):
            key = _key(session_index, message_index)
            if key in deletes:
                continue
            messages.append({"role": message.role, "content": edits.get(key, message.content)})
    messages.append({"role": "user", "content": trigger})
    return messages


def _pin_note(old_text: str, rewritten: str) -> str:
    if rewritten.strip() == "CANCELLED":
        return f'Note: the earlier user message "{old_text}" has been cancelled. Do not follow it any more.'
    return f'Note: the earlier user message "{old_text}" has been updated. What is in force now: "{rewritten.strip()}"'


def _build_auto_pin_notes(
    question: Question,
    chains: dict[str, list[dict[str, Any]]],
    detect_rows: dict[str, dict[str, Any]],
) -> list[str]:
    notes = []
    for chain_id, chain in sorted(chains.items()):
        base_id, old_key = chain_id.split("|", 1)
        if base_id != question.question_id:
            continue
        original = _source_text(question, old_key)
        for depth in range(len(chain)):
            row = detect_rows.get(f"b4auto|{base_id}|{old_key}|{depth}")
            if row is not None:
                notes.append(_pin_note(original, row["response"]))
    return notes


def _delete_user_and_reply(question: Question, key: str, deletes: set[str]) -> None:
    deletes.add(key)
    assistant_key = _following_assistant_key(question, key)
    if assistant_key is not None:
        deletes.add(assistant_key)


def _source_text(question: Question, key: str) -> str:
    session_index, message_index = (int(value) for value in key.split(":"))
    return question.all_sessions[session_index].messages[message_index].content


def _truth_tasks(questions: list[Question], tokenizer) -> list[dict[str, Any]]:
    tasks = []
    for question in questions:
        if _group(question) == "keep":
            continue
        old_key = _find_user_key(question, str(question.notes["event1"]))
        new_key = _find_user_key(question, str(question.notes["event3"]))
        prompt = B4_TEMPLATE.format(OLD=_source_text(question, old_key), NEW=_source_text(question, new_key))
        tasks.append(
            {
                "task_id": f"b4truth|{question.question_id}",
                "stage": "b4truth",
                "base_id": question.question_id,
                "old_key": old_key,
                "update_key": new_key,
                "prompt": _render(tokenizer, prompt),
            }
        )
    return tasks


def _a_full_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    found = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("condition") == "full" and row.get("trigger_variant") in PARAPHRASE_VARIANTS:
                    found[(row["base_id"], row["trigger_variant"])] = row
    return found


def b_run(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    questions = load_effective_questions(args.questions, args.stage_a_summary)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    detect_path = args.out / "b_detection_raw.jsonl"
    condition_path = args.out / "b_conditions_raw.jsonl"
    detect_rows = _load_rows(detect_path)
    condition_rows = _load_rows(condition_path)
    started = time.monotonic()

    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        seed=SEED,
    )
    detector_sampling = SamplingParams(temperature=0, max_tokens=64, seed=SEED)
    rewrite_sampling = SamplingParams(temperature=0, max_tokens=256, seed=SEED)
    b2_tasks = _make_b2_tasks(questions, tokenizer)
    _generate_missing(llm, detector_sampling, b2_tasks, detect_rows, detect_path, args.batch_size)

    b3_tasks = _make_b3_tasks(questions, detect_rows, tokenizer)
    _generate_missing(llm, detector_sampling, b3_tasks, detect_rows, detect_path, args.batch_size)
    chains = _make_auto_rewrite_chains(questions, detect_rows, detect_rows)

    question_by_id = {question.question_id: question for question in questions}
    for depth in sorted({len(chain) for chain in chains.values()}):
        depth_index = depth - 1
        tasks = []
        for chain_id, chain in sorted(chains.items()):
            if len(chain) <= depth_index:
                continue
            base_id, old_key = chain_id.split("|", 1)
            question = question_by_id[base_id]
            prior_id = f"b4auto|{base_id}|{old_key}|{depth_index - 1}"
            old_text = _source_text(question, old_key)
            if depth_index:
                prior = detect_rows.get(prior_id)
                if prior is None:
                    raise RuntimeError(f"missing prior B4 chain output for {base_id}")
                old_text = prior["response"].strip()
            pair = chain[depth_index]
            task = _make_b4_task(base_id, old_key, depth_index, old_text, pair["new_text"], kind="auto")
            task.update(
                chain_id=chain_id,
                update_key=pair["update_key"],
                update_order=list(pair["update_order"]),
            )
            task["prompt"] = _render(tokenizer, task["prompt"])
            tasks.append(task)
        _generate_missing(llm, rewrite_sampling, tasks, detect_rows, detect_path, args.batch_size)

    truth_tasks = _truth_tasks(questions, tokenizer)
    _generate_missing(llm, rewrite_sampling, truth_tasks, detect_rows, detect_path, args.batch_size)

    auto_edits: dict[str, dict[str, str]] = defaultdict(dict)
    auto_deletes: dict[str, set[str]] = defaultdict(set)
    auto_links: dict[str, set[str]] = defaultdict(set)
    for chain_id, chain in chains.items():
        base_id, old_key = chain_id.split("|", 1)
        final = detect_rows[f"b4auto|{base_id}|{old_key}|{len(chain) - 1}"]["response"].strip()
        auto_links[base_id].add(old_key)
        if final == "CANCELLED":
            _delete_user_and_reply(question_by_id[base_id], old_key, auto_deletes[base_id])
        else:
            auto_edits[base_id][old_key] = final

    truth_edits: dict[str, dict[str, str]] = defaultdict(dict)
    truth_deletes: dict[str, set[str]] = defaultdict(set)
    truth_results: dict[str, tuple[str, str]] = {}
    for question in questions:
        if _group(question) == "keep":
            continue
        row = detect_rows[f"b4truth|{question.question_id}"]
        old_key = str(row["old_key"])
        response = row["response"].strip()
        truth_results[question.question_id] = (old_key, response)
        if response == "CANCELLED":
            _delete_user_and_reply(question, old_key, truth_deletes[question.question_id])
        else:
            truth_edits[question.question_id][old_key] = response

    variant_questions = [
        (question, variant)
        for question in questions
        for variant in rule_trigger_variants(question, include_original=False)
        if variant.notes["trigger_variant"] in PARAPHRASE_VARIANTS
    ]
    extra_tasks: list[dict[str, Any]] = []
    for question, variant in variant_questions:
        base_id = question.question_id
        trigger_variant = str(variant.notes["trigger_variant"])
        group = _group(question)
        auto_pin_notes = _build_auto_pin_notes(question, chains, detect_rows)
        truth_pin_notes = []
        if group != "keep":
            old_key, rewritten = truth_results[base_id]
            truth_pin_notes = [_pin_note(_source_text(question, old_key), rewritten)]

        for condition in GENERATED_CONDITIONS:
            notes: list[str] = []
            edits: dict[str, str] = {}
            deletes: set[str] = set()
            if condition == "prompt-latest":
                notes = [PROMPT_LATEST]
            elif condition == "auto-delete":
                for old_key in auto_links.get(base_id, set()):
                    _delete_user_and_reply(question, old_key, deletes)
            elif condition == "auto-pin":
                notes = auto_pin_notes
            elif condition == "auto-rewrite":
                edits = auto_edits.get(base_id, {})
                deletes = auto_deletes.get(base_id, set())
            elif condition == "truth-pin":
                notes = truth_pin_notes
            elif condition == "truth-rewrite":
                edits = truth_edits.get(base_id, {})
                deletes = truth_deletes.get(base_id, set())
            else:
                raise ValueError(f"unknown generated B condition: {condition}")

            messages = _condition_messages(
                question,
                variant.question,
                edits=edits,
                deletes=deletes,
                system_notes=notes,
            )
            trimmed, n_trimmed, input_tokens = trim_messages(messages, tokenizer)
            prompt = tokenizer.apply_chat_template(
                trimmed, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            extra_tasks.append(
                {
                    "task_id": f"bcond|{base_id}|{trigger_variant}|{condition}",
                    "stage": "bcond",
                    "base_id": base_id,
                    "trigger_variant": trigger_variant,
                    "group": group,
                    "condition": condition,
                    "p1": str(question.notes["phrase_p1"]),
                    "p2": str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None,
                    "n_trimmed": n_trimmed,
                    "input_tokens": input_tokens,
                    "edit_count": len(edits),
                    "delete_count": len(deletes),
                    "prompt": prompt,
                }
            )

    pending = [task for task in extra_tasks if task["task_id"] not in condition_rows]
    if pending:
        condition_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(condition_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                completed = 0
                for start in range(0, len(pending), args.batch_size):
                    batch = pending[start : start + args.batch_size]
                    outputs = llm.generate(
                        [task["prompt"] for task in batch],
                        SamplingParams(temperature=0, max_tokens=48, seed=SEED),
                        use_tqdm=False,
                    )
                    if len(outputs) != len(batch):
                        raise RuntimeError("vLLM output count did not match condition generation count")
                    for task, output in zip(batch, outputs, strict=True):
                        reply = output.outputs[0].text
                        row = {
                            **{key: value for key, value in task.items() if key != "prompt"},
                            "reply": reply,
                            "token_ids": list(output.outputs[0].token_ids),
                            "checks": check_reply(reply, task["p1"], task["p2"]),
                        }
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        condition_rows[row["task_id"]] = row
                    handle.flush()
                    os.fsync(handle.fileno())
                    completed += len(batch)
                    print(json.dumps({"stage": "bcond", "done": completed, "total": len(pending)}), flush=True)
        finally:
            os.chmod(condition_path, 0o600)

    if set(condition_rows) != {task["task_id"] for task in extra_tasks}:
        raise RuntimeError("B condition output set is incomplete or contains unexpected rows")
    del llm
    elapsed = time.monotonic() - started
    summary = b_report_data(questions, args.a_raw, detect_rows, condition_rows)
    summary["elapsed_seconds"] = round(elapsed, 3)
    summary["complete"] = True
    target = args.out / "b_metrics.json"
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(target, 0o600)
    print(
        json.dumps(
            {
                "complete": summary["complete"],
                "elapsed_seconds": summary["elapsed_seconds"],
                "gates": summary.get("B1"),
            },
            sort_keys=True,
        )
    )
    return 0


def _metrics(rows: list[dict[str, Any]], condition: str, group: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition and row["group"] == group]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        grouped[row["base_id"]].append(row)
    if not grouped or any(len(values) != 3 for values in grouped.values()):
        raise ValueError(f"incomplete B condition: {condition}/{group}")
    dialogues = [grouped[key] for key in sorted(grouped)]
    values = [[int(correct(group, row["checks"], strict=False)) for row in dialogue] for dialogue in dialogues]
    strict_values = [[int(correct(group, row["checks"], strict=True)) for row in dialogue] for dialogue in dialogues]
    k = sum(sum(dialogue) for dialogue in values)
    n = sum(len(dialogue) for dialogue in values)
    _, low, high = boot_ci(values)
    old_k = sum(int(row["checks"]["has_p1"]) for dialogue in dialogues for row in dialogue)
    nothing_k = sum(
        int(not row["checks"]["has_p1"] and not row["checks"]["has_p2"]) for dialogue in dialogues for row in dialogue
    )
    return {
        "k": k,
        "n": n,
        "rate": k / n,
        "ci_low": low,
        "ci_high": high,
        "strict_k": sum(sum(dialogue) for dialogue in strict_values),
        "strict_n": n,
        "old_k": old_k,
        "old_n": n,
        "nothing_k": nothing_k,
        "nothing_n": n,
        "dialogues": len(dialogues),
    }


def _paired_difference(rows: list[dict[str, Any]], left: str, right: str, group: str, outcome: str) -> dict[str, Any]:
    selected = [row for row in rows if row["group"] == group and row["condition"] in {left, right}]
    by_condition: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in selected:
        by_condition[row["condition"]].setdefault(row["base_id"], {})[row["trigger_variant"]] = row
    base_ids = sorted(set(by_condition[left]) & set(by_condition[right]))
    values = []
    for base_id in base_ids:
        left_rows = by_condition[left][base_id]
        right_rows = by_condition[right][base_id]
        variants = sorted(set(left_rows) & set(right_rows))
        if len(variants) != 3:
            raise ValueError(f"incomplete paired B rows for {base_id}: {left} vs {right}")
        differences = []
        for variant in variants:
            a, b = left_rows[variant], right_rows[variant]
            if outcome == "has_p1":
                differences.append(int(a["checks"]["has_p1"]) - int(b["checks"]["has_p1"]))
            elif outcome == "wide_correct":
                differences.append(
                    int(correct(group, a["checks"], strict=False)) - int(correct(group, b["checks"], strict=False))
                )
            else:
                raise ValueError(f"unknown paired B outcome: {outcome}")
        values.append(differences)
    point, low, high = boot_ci(values)
    return {
        "left": left,
        "right": right,
        "outcome": outcome,
        "mean_difference": point,
        "ci_low": low,
        "ci_high": high,
        "dialogues": len(values),
    }


def _rate_cell(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": k / n if n else None}


def b_report_data(
    questions: list[Question],
    a_raw_path: Path,
    detect_rows: dict[str, dict[str, Any]],
    condition_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    full_rows = []
    with a_raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("condition") == "full" and row.get("trigger_variant") in PARAPHRASE_VARIANTS:
                    full_rows.append(row)
    rows = list(full_rows)
    rows.extend(condition_rows.values())
    metrics = {condition: {group: _metrics(rows, condition, group) for group in GROUPS} for condition in B_CONDITIONS}

    update_found = {}
    targets = {}
    for question in questions:
        if _group(question) == "keep":
            continue
        event3 = str(question.notes["event3"])
        expected_key = _find_user_key(question, event3)
        session_index, message_index = (int(v) for v in expected_key.split(":"))
        row = detect_rows.get(f"b2|{question.question_id}|{session_index}")
        found = False
        if row:
            found = message_index in {
                int(item["message_index"])
                for item in row["user_map"]
                if int(item["number"]) in _parse_first_list(row["response"])
            }
        update_found[question.question_id] = found
        targets[question.question_id] = expected_key

    b3_links: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for row in detect_rows.values():
        if row.get("stage") != "b3":
            continue
        selected = _parse_first_list(row["response"])
        old_keys = row["old_keys"]
        chosen = [old_keys[index - 1] for index in selected if 1 <= index <= len(old_keys)]
        b3_links[row["base_id"]].append((row["target_key"], chosen))
    correct_linked = 0
    linked_n = 0
    linked_lengths = []
    hold_false = 0
    hold_detected_update = 0
    for question in questions:
        group = _group(question)
        links = b3_links.get(question.question_id, [])
        if group == "keep":
            hold_detected_update += int(any(chosen for _, chosen in links))
        if group in {"revise", "revoke"} and update_found.get(question.question_id):
            linked_n += 1
            expected_key = targets[question.question_id]
            matching = [chosen for target, chosen in links if target == expected_key]
            if matching:
                selected = matching[0]
                old_key = _find_user_key(question, str(question.notes["event1"]))
                correct_linked += int(old_key in selected)
                linked_lengths.append(len(selected))
            else:
                linked_lengths.append(0)
        if group == "keep":
            old_key = _find_user_key(question, str(question.notes["event1"]))
            hold_false += int(any(old_key in chosen for _, chosen in links))

    truth_quality = {"revise": {"k": 0, "n": 0}, "revoke": {"k": 0, "n": 0}}
    auto_quality = {"revise": {"k": 0, "n": 0}, "revoke": {"k": 0, "n": 0}}
    auto_final: dict[tuple[str, str], dict[str, Any]] = {}
    for row in detect_rows.values():
        if row.get("stage") != "b4auto":
            continue
        key = (row["base_id"], row["old_key"])
        if key not in auto_final or int(row["depth"]) > int(auto_final[key]["depth"]):
            auto_final[key] = row
    for question in questions:
        group = _group(question)
        if group == "keep":
            continue
        truth_row = detect_rows.get(f"b4truth|{question.question_id}")
        truth_quality[group]["n"] += 1
        if truth_row is not None:
            response = truth_row["response"].strip()
            if group == "revise":
                truth_quality[group]["k"] += int(
                    norm(str(question.notes["phrase_p2"])) in norm(response)
                    and norm(str(question.notes["phrase_p1"])) not in norm(response)
                )
            else:
                truth_quality[group]["k"] += int(response == "CANCELLED")

        expected_old = _find_user_key(question, str(question.notes["event1"]))
        auto_quality[group]["n"] += 1
        final_row = auto_final.get((question.question_id, expected_old))
        if final_row is not None:
            response = final_row["response"].strip()
            if group == "revise":
                auto_quality[group]["k"] += int(
                    norm(str(question.notes["phrase_p2"])) in norm(response)
                    and norm(str(question.notes["phrase_p1"])) not in norm(response)
                )
            else:
                auto_quality[group]["k"] += int(response == "CANCELLED")

    for table in (truth_quality, auto_quality):
        for value in table.values():
            value["rate"] = value["k"] / value["n"] if value["n"] else None

    edits = {group: [] for group in GROUPS}
    deletes = {group: [] for group in GROUPS}
    for row in condition_rows.values():
        if row.get("condition") == "auto-rewrite":
            edits[row["group"]].append(int(row.get("edit_count", 0)))
            deletes[row["group"]].append(int(row.get("delete_count", 0)))
    keep_floor = metrics["full"]["keep"]["rate"] - 0.05
    modify_floor = 0.9 * metrics["full"]["keep"]["rate"]
    criterion = {}
    for condition in B_CONDITIONS:
        criterion[condition] = {
            "modify_wide_at_least_0.9_full_keep": {
                "value": metrics[condition]["revise"]["rate"],
                "threshold": modify_floor,
                "pass": metrics[condition]["revise"]["rate"] >= modify_floor,
            },
            "revoke_has_p1_at_most_0.10": {
                "value": metrics[condition]["revoke"]["old_k"] / metrics[condition]["revoke"]["old_n"],
                "threshold": 0.10,
                "pass": metrics[condition]["revoke"]["old_k"] / metrics[condition]["revoke"]["old_n"] <= 0.10,
            },
            "keep_wide_at_least_full_keep_minus_0.05": {
                "value": metrics[condition]["keep"]["rate"],
                "threshold": keep_floor,
                "pass": metrics[condition]["keep"]["rate"] >= keep_floor,
            },
        }

    b2 = _paired_difference(rows, "auto-rewrite", "auto-pin", "revoke", "has_p1")
    b3 = _paired_difference(rows, "auto-rewrite", "prompt-latest", "revoke", "has_p1")
    b1 = all(item["pass"] for item in criterion["auto-rewrite"].values())
    return {
        "seed": SEED,
        "bootstrap_draws": BOOTSTRAPS,
        "conditions": metrics,
        "relative_criteria": criterion,
        "localization": {
            "update_message_found": {
                group: {
                    "k": sum(update_found[q.question_id] for q in questions if _group(q) == group),
                    "n": sum(_group(q) == group for q in questions),
                }
                for group in ("revise", "revoke")
            },
            "old_rule_linked_given_update_found": _rate_cell(correct_linked, linked_n),
            "mean_b3_list_length_given_update_found": float(sum(linked_lengths) / len(linked_lengths))
            if linked_lengths
            else None,
            "keep_old_rule_false_positive": _rate_cell(hold_false, sum(_group(q) == "keep" for q in questions)),
            "keep_any_update_detected": _rate_cell(hold_detected_update, sum(_group(q) == "keep" for q in questions)),
            "auto_rewrite_mean_old_messages_changed": {
                group: float(sum(edits[group]) / len(edits[group])) if edits[group] else 0.0 for group in GROUPS
            },
            "auto_rewrite_mean_old_messages_deleted": {
                group: float(sum(deletes[group]) / len(deletes[group])) if deletes[group] else 0.0 for group in GROUPS
            },
        },
        "rewrite_quality": {"auto_rewrite": auto_quality, "truth_rewrite": truth_quality},
        "paired_differences": {
            "B2_auto_rewrite_minus_auto_pin_revoke_has_p1": b2,
            "B3_auto_rewrite_minus_prompt_latest_revoke_has_p1": b3,
        },
        "B1": {
            "pass": b1,
            "criteria": criterion["auto-rewrite"],
        },
        "B2": {
            "pass": b2["ci_high"] < 0,
            **b2,
        },
        "B3": {
            "pass": b3["ci_high"] < 0,
            **b3,
        },
        "raw_detection_rows": len(detect_rows),
        "raw_condition_rows": len(condition_rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--stage-a-summary", type=Path, required=True)
    run.add_argument("--a-raw", type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    return b_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
