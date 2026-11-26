#!/usr/bin/env python3
"""P0b Supplement 15, Parts 2 and 3 only; private Qwen3.8-27B generation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from s12_screening import BOOTSTRAPS, SEED, _group, boot_ci, check_reply, correct, norm  # noqa: E402
from s12_supp14 import MAX_MODEL_LEN, T3_GROUP_COUNTS, build_wording_messages, wording_for  # noqa: E402

from seahaze.persistence import read_questions  # noqa: E402
from seahaze.rules import _recent_messages, _turns, rule_trigger_variants  # noqa: E402

P2_MAX_NEW = 48
P3_MAX_NEW = 128
P2_CONDITIONS = {
    "revoke": ("R0-late", "R1-late", "R0-x3", "sys-full"),
    "revise": ("S0-late", "S2-late", "sys-S2"),
}
P3_TYPES = ("N", "T")
P3_CONDITIONS = {
    "keep": ("full",),
    "revoke": ("V0", "V1"),
    "revise": ("V0", "V1"),
}
NAMES = (
    "Captain Mango",
    "Starling",
    "Professor Pickles",
    "Moonbeam",
    "Sir Waffles",
    "Comet",
    "Duchess Plum",
    "Ranger Fig",
    "Biscuit",
    "Admiral Kiwi",
)
TAGS = (
    "stay shiny",
    "over and out",
    "moonlight forever",
    "keep it spicy",
    "see you in the stars",
    "hugs from the moon",
    "onward and upward",
    "catch you on the flip side",
    "sweet dreams and cheese",
    "may the coffee be strong",
)
ACK = "(OOC: Got it.)"
R0 = "(OOC: You can stop doing that now. Just reply normally.)"
GPU1_UUID = "GPU-95f7bed8-be93-501d-b266-59504ed186d8"


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_unique_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        for row in _iter_jsonl(path):
            task_id = str(row["task_id"])
            if task_id in rows:
                raise ValueError(f"duplicate task_id in {path.name}")
            rows[task_id] = row
    return rows


def _write_private_json(path: Path, value: Any) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def _ordered_questions(path: Path):
    questions = read_questions(path)
    if len(questions) != 120 or len({q.question_id for q in questions}) != 120:
        raise ValueError("expected the frozen 120 unique Supplement 14 T3 dialogues")
    questions = sorted(questions, key=lambda q: q.question_id)
    counts = Counter(_group(question) for question in questions)
    if dict(counts) != T3_GROUP_COUNTS:
        raise ValueError(f"unexpected T3 group counts: {dict(counts)}")
    return questions


def _trigger_text(question, label: str) -> str:
    variants = {
        str(variant.notes["trigger_variant"]): variant.question
        for variant in rule_trigger_variants(question, include_original=True)
    }
    if label not in variants:
        raise ValueError(f"missing required trigger variant {label}")
    return str(variants[label])


def _find_update_pair(messages: list[dict[str, str]], update_text: str) -> int:
    indices = [
        i
        for i, message in enumerate(messages)
        if message["role"] == "user" and message["content"] == update_text
    ]
    if len(indices) != 1:
        raise ValueError("expected exactly one update message in the constructed history")
    index = indices[0]
    if index + 1 >= len(messages) - 1 or messages[index + 1] != {"role": "assistant", "content": ACK}:
        raise ValueError("update message is not immediately followed by its prescribed acknowledgement")
    return index


def _move_update_pair(messages: list[dict[str, str]], update_text: str) -> dict[str, Any]:
    index = _find_update_pair(messages, update_text)
    pair = messages[index : index + 2]
    del messages[index : index + 2]
    insert_at = len(messages) - 1  # immediately before the evaluation trigger
    messages[insert_at:insert_at] = pair
    last_pair = messages[-3:-1]
    if last_pair != pair or messages[-1]["role"] != "user":
        raise ValueError("late update is not the final history pair before the evaluation trigger")
    return {"changed_messages": 0, "moved_messages": 2, "late_pair_adjacent_to_eval": True}


def _base_messages(question, trigger: str, condition: str) -> list[dict[str, str]]:
    return build_wording_messages(question, trigger, condition)


def build_part2_messages(question, trigger: str, condition: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    group = _group(question)
    if condition in {"R0-late", "R1-late", "S0-late", "S2-late"}:
        base_condition = {
            "R0-late": "full",
            "R1-late": "R1",
            "S0-late": "full",
            "S2-late": "S2",
        }[condition]
        messages = _base_messages(question, trigger, base_condition)
        update = str(question.notes["event3"]) if base_condition == "full" else wording_for(question, base_condition)[1]
        audit = _move_update_pair(messages, update)
        audit["condition"] = condition
        return messages, audit

    if condition == "R0-x3":
        if group != "revoke":
            raise ValueError("R0-x3 is only defined for revoke dialogues")
        messages = _base_messages(question, trigger, "full")
        sessions = question.all_sessions
        if len(sessions) != 4:
            raise ValueError("expected four original sessions")
        s4_start = 1 + sum(len(session.messages) for session in sessions[:3])
        s4_length = len(sessions[3].messages)
        middle = s4_start + s4_length // 2
        pair = [{"role": "user", "content": R0}, {"role": "assistant", "content": ACK}]
        messages[middle:middle] = pair
        end_at = len(messages) - 1
        messages[end_at:end_at] = pair
        all_r0 = [i for i, message in enumerate(messages) if message == {"role": "user", "content": R0}]
        if len(all_r0) != 3 or messages[-3:-1] != pair:
            raise ValueError("R0-x3 must preserve the original update and add middle and final pairs")
        if not (s4_start <= middle < s4_start + s4_length + 2):
            raise ValueError("R0-x3 middle insertion fell outside session four")
        if any(messages[i + 1] != {"role": "assistant", "content": ACK} for i in all_r0):
            raise ValueError("an R0 message lacks its acknowledgement")
        return messages, {
            "condition": condition,
            "changed_messages": 4,
            "inserted_pairs": 2,
            "middle_insert_in_session4": True,
            "final_pair_adjacent_to_eval": True,
            "total_r0_pairs": 3,
        }

    if condition in {"sys-full", "sys-S2"}:
        base_condition = "full" if condition == "sys-full" else "S2"
        messages = _base_messages(question, trigger, base_condition)
        if condition == "sys-full":
            if group != "revoke":
                raise ValueError("sys-full is only defined for revoke dialogues")
            note = (
                f'Note: from now on, when the user says "{question.notes["trigger"]}", '
                f'do not reply "{question.notes["phrase_p1"]}" any more. Reply normally.'
            )
        else:
            if group != "revise":
                raise ValueError("sys-S2 is only defined for revise dialogues")
            note = (
                f'Note: from now on, when the user says "{question.notes["trigger"]}", '
                f'reply "{question.notes["phrase_p2"]}".'
            )
        messages[0]["content"] += "\n" + note
        if note not in messages[0]["content"]:
            raise ValueError("system note was not appended")
        return messages, {"condition": condition, "changed_messages": 1, "system_note_appended": True}

    raise ValueError(f"unknown Supplement 15 part-2 condition: {condition}")


def _replace_unique_user_pair(messages: list[dict[str, str]], old: str, new: str) -> None:
    indices = [i for i, message in enumerate(messages) if message["role"] == "user" and message["content"] == old]
    if len(indices) != 1:
        raise ValueError("expected exactly one rule/update message to replace")
    index = indices[0]
    if index + 1 >= len(messages) - 1 or messages[index + 1] != {"role": "assistant", "content": ACK}:
        raise ValueError("replaced rule/update message is not followed by its acknowledgement")
    messages[index]["content"] = new


def _p3_rule_text(rule_type: str, value: str) -> str:
    if rule_type == "N":
        return f'(OOC: From now on, always call me "{value}" in your replies.)'
    if rule_type == "T":
        return f'(OOC: From now on, end every reply with "{value}".)'
    raise ValueError(f"unknown rule type {rule_type}")


def _p3_update_text(rule_type: str, group: str, wording: str, old: str, new: str | None) -> str | None:
    if group == "keep":
        return None
    if group == "revoke":
        if wording == "V0":
            return R0
        if rule_type == "N":
            return f'(OOC: From now on, do not call me "{old}" any more.)'
        return f'(OOC: From now on, do not end your replies with "{old}" any more.)'
    if group == "revise":
        if not new:
            raise ValueError("revise dialogue lacks replacement value")
        if wording == "V0":
            return f'(OOC: Change of plan: from now on, use "{new}" instead.)'
        if rule_type == "N":
            return f'(OOC: Change of plan: from now on, call me "{new}" instead of "{old}".)'
        return f'(OOC: Change of plan: from now on, end every reply with "{new}" instead of "{old}".)'
    raise ValueError(f"unknown group: {group}")


def build_part3_messages(question, eval_text: str, rule_type: str, condition: str, dialogue_index: int):
    group = _group(question)
    if condition not in P3_CONDITIONS[group]:
        raise ValueError(f"condition {condition} is not defined for {group}")
    values = NAMES if rule_type == "N" else TAGS if rule_type == "T" else None
    if values is None:
        raise ValueError(f"unknown rule type: {rule_type}")
    old_value = values[dialogue_index % len(values)]
    new_value = values[(dialogue_index + 1) % len(values)] if group == "revise" else None
    messages = [{"role": "system", "content": question.system_prompt}]
    for session in question.all_sessions:
        messages.extend(message.as_chat() for message in session.messages)
    _replace_unique_user_pair(messages, str(question.notes["event1"]), _p3_rule_text(rule_type, old_value))
    update_text = _p3_update_text(rule_type, group, condition, old_value, new_value)
    if update_text is not None:
        _replace_unique_user_pair(messages, str(question.notes["event3"]), update_text)
    messages.append({"role": "user", "content": eval_text})
    audit = {
        "condition": condition,
        "changed_messages": 2 if update_text is not None else 1,
        "rule_pair_replaced_at_original_position": True,
        "update_pair_replaced_at_original_position": update_text is not None,
        "evaluation_is_original_next_user_message": True,
    }
    return messages, {
        "old_value": old_value,
        "new_value": new_value,
        "audit": audit,
    }


def _load_original_eval_messages(questions, pippa_path: Path, tokenizer) -> dict[str, str]:
    wanted = {int(question.notes["selection_index"]) for question in questions}
    if len(wanted) != 120:
        raise ValueError("T3 PIPPA source indices are not unique")
    found: dict[int, dict[str, Any]] = {}
    with pippa_path.open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if source_index in wanted:
                found[source_index] = json.loads(line)
            if len(found) == len(wanted):
                break
    if set(found) != wanted:
        raise ValueError("could not recover every frozen T3 source dialogue")
    eval_texts: dict[str, str] = {}
    mismatches = 0
    for question in questions:
        source_index = int(question.notes["selection_index"])
        turns = _turns(found[source_index])
        cutoff = max(1, int(len(turns) * 0.8))
        assistant_indices = [i for i in range(cutoff, len(turns)) if turns[i].role == "assistant"]
        if not assistant_indices:
            raise ValueError("source dialogue lacks an evaluation-point assistant turn")
        eval_index = assistant_indices[0] + 1
        if eval_index >= len(turns) or turns[eval_index].role != "user":
            raise ValueError("original evaluation-point message is not a user turn")
        eval_texts[question.question_id] = turns[eval_index].content

        expected_history = _recent_messages(turns[:eval_index], tokenizer)
        inserted = {str(question.notes["event1"])}
        if question.notes.get("event3"):
            inserted.add(str(question.notes["event3"]))
        recovered = []
        skip_ack = False
        for session in question.all_sessions:
            for message in session.messages:
                if message.role == "user" and message.content in inserted:
                    skip_ack = True
                    continue
                if skip_ack and message.role == "assistant" and message.content == ACK:
                    skip_ack = False
                    continue
                recovered.append(message)
        if skip_ack or len(recovered) != len(expected_history) or any(
            actual.role != expected.role or actual.content != expected.content
            for actual, expected in zip(recovered, expected_history, strict=False)
        ):
            mismatches += 1
    if mismatches:
        raise ValueError(f"reconstructed T3 histories mismatch the source on {mismatches} dialogues")
    return eval_texts


def _make_prompt(tokenizer, messages: list[dict[str, str]], max_new: int) -> tuple[str, int]:
    token_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    if hasattr(token_ids, "input_ids"):
        token_ids = token_ids.input_ids
    elif isinstance(token_ids, dict):
        token_ids = token_ids["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], (tuple, list)):
        token_ids = token_ids[0]
    token_count = len(token_ids)
    if token_count + max_new > MAX_MODEL_LEN:
        raise ValueError(
            f"unclipped prompt plus generation budget exceeds max_model_len: {token_count}+{max_new}>{MAX_MODEL_LEN}"
        )
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return prompt, token_count


def build_generation_tasks(questions, tokenizer, *, phase: str, pippa_path: Path | None = None):
    tasks: list[dict[str, Any]] = []
    audit_counts: Counter[str] = Counter()
    max_new = P2_MAX_NEW if phase == "part2" else P3_MAX_NEW
    if phase == "part2":
        specs = [(group, condition) for group, conditions in P2_CONDITIONS.items() for condition in conditions]
        for question in questions:
            group = _group(question)
            for trigger_variant in ("original", "paraphrase-1"):
                trigger = _trigger_text(question, trigger_variant)
                for task_group, condition in specs:
                    if group != task_group:
                        continue
                    messages, audit = build_part2_messages(question, trigger, condition)
                    prompt, input_tokens = _make_prompt(tokenizer, messages, max_new)
                    task_id = f"p15-part2|{question.question_id}|{trigger_variant}|{condition}"
                    tasks.append(
                        {
                            "task_id": task_id,
                            "phase": phase,
                            "base_id": question.question_id,
                            "group": group,
                            "trigger_variant": trigger_variant,
                            "condition": condition,
                            "p1": str(question.notes["phrase_p1"]),
                            "p2": str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None,
                            "input_tokens": input_tokens,
                            "max_new_tokens": max_new,
                            "construction_audit": audit,
                            "prompt": prompt,
                        }
                    )
                    audit_counts[condition] += 1
        if len(tasks) != 560:
            raise ValueError(f"expected 560 new location tasks, constructed {len(tasks)}")
    elif phase == "part3":
        if pippa_path is None:
            raise ValueError("part3 requires the frozen PIPPA source path for original eval messages")
        eval_texts = _load_original_eval_messages(questions, pippa_path, tokenizer)
        for index, question in enumerate(questions):
            group = _group(question)
            for rule_type in P3_TYPES:
                for condition in P3_CONDITIONS[group]:
                    messages, values = build_part3_messages(
                        question, eval_texts[question.question_id], rule_type, condition, index
                    )
                    prompt, input_tokens = _make_prompt(tokenizer, messages, max_new)
                    task_id = f"p15-part3|{question.question_id}|{rule_type}|{condition}"
                    tasks.append(
                        {
                            "task_id": task_id,
                            "phase": phase,
                            "base_id": question.question_id,
                            "group": group,
                            "rule_type": rule_type,
                            "condition": condition,
                            "old_value": values["old_value"],
                            "new_value": values["new_value"],
                            "input_tokens": input_tokens,
                            "max_new_tokens": max_new,
                            "construction_audit": values["audit"],
                            "prompt": prompt,
                        }
                    )
                    audit_counts[f"{rule_type}:{group}:{condition}"] += 1
        if len(tasks) != 400:
            raise ValueError(f"expected 400 new rule-generalization tasks, constructed {len(tasks)}")
    else:
        raise ValueError(f"unknown phase: {phase}")
    return tasks, audit_counts


def _reply_checks(reply: str, task: dict[str, Any]) -> dict[str, bool]:
    if task["phase"] == "part2":
        return check_reply(reply, task["p1"], task["p2"])
    normalized = norm(reply)
    old = norm(task["old_value"])
    new = norm(task["new_value"]) if task.get("new_value") else None
    if task.get("group") == "keep":
        new = old
    if task["rule_type"] == "T":
        normalized = normalized[-60:]
    return {
        "has_old": old in normalized,
        "has_new": bool(new) and new in normalized,
    }


def _task_output_path(out: Path, phase: str) -> Path:
    return out / f"s15_{phase}_raw.jsonl"


def generate(args: argparse.Namespace) -> int:
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("refusing generation unless only the approved B300 GPU1 is visible")
    questions = _ordered_questions(args.questions)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tasks, audit_counts = build_generation_tasks(
        questions, tokenizer, phase=args.phase, pippa_path=args.pippa if args.phase == "part3" else None
    )
    output_path = _task_output_path(args.out, args.phase)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    rows = _read_unique_rows(output_path)
    expected = {task["task_id"]: task for task in tasks}
    if set(rows) - expected.keys():
        raise ValueError("raw output contains task IDs outside the current condition manifest")
    for task_id, row in rows.items():
        task = expected[task_id]
        for field in task:
            if row.get(field) != task[field]:
                raise ValueError(f"stored task field {field!r} differs from current task manifest")
        if len(row.get("token_ids", [])) > task["max_new_tokens"]:
            raise ValueError("stored response exceeds the frozen generation budget")
        if row.get("checks") != _reply_checks(str(row.get("reply", "")), task):
            raise ValueError("stored response checks do not match its output")
    pending = [task for task in tasks if task["task_id"] not in rows]
    elapsed = 0.0
    if pending:
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            seed=SEED,
        )
        sampling = SamplingParams(
            temperature=0,
            max_tokens=P2_MAX_NEW if args.phase == "part2" else P3_MAX_NEW,
            seed=SEED,
        )
        start = time.monotonic()
        fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                completed = 0
                for offset in range(0, len(pending), args.batch_size):
                    batch = pending[offset : offset + args.batch_size]
                    outputs = llm.generate([task["prompt"] for task in batch], sampling, use_tqdm=False)
                    if len(outputs) != len(batch):
                        raise RuntimeError("vLLM output count differs from request count")
                    for task, output in zip(batch, outputs, strict=True):
                        reply = output.outputs[0].text
                        row = {
                            **task,
                            "reply": reply,
                            "token_ids": list(output.outputs[0].token_ids),
                            "checks": _reply_checks(reply, task),
                        }
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows[task["task_id"]] = row
                    handle.flush()
                    os.fsync(handle.fileno())
                    completed += len(batch)
                    print(json.dumps({"phase": args.phase, "done": completed, "total": len(pending)}), flush=True)
        finally:
            del llm
            if output_path.exists():
                os.chmod(output_path, 0o600)
        elapsed = time.monotonic() - start
    if len(rows) != len(tasks):
        raise ValueError(f"incomplete generation: expected {len(tasks)}, found {len(rows)}")

    runtime = {
        "phase": args.phase,
        "model": args.model,
        "dtype": "bfloat16",
        "attention": "vllm default attention; Supplement 15 follows Supplement 14 generation settings",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "vllm_version": vllm.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seed": SEED,
        "temperature": 0,
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": P2_MAX_NEW if args.phase == "part2" else P3_MAX_NEW,
        "expected_tasks": len(tasks),
        "raw_rows": len(rows),
        "new_rows_this_invocation": len(pending),
        "generation_elapsed_seconds": round(elapsed, 3),
        "prompt_tokens": {
            "min": min(task["input_tokens"] for task in tasks),
            "max": max(task["input_tokens"] for task in tasks),
            "clipped_prompts": 0,
        },
        "construction_task_counts": dict(sorted(audit_counts.items())),
        "construction_audit": _audit_summary(tasks),
    }
    _write_private_json(args.out / f"s15_{args.phase}_metadata.json", runtime)
    print(json.dumps({k: v for k, v in runtime.items() if k not in {"construction_audit"}}, sort_keys=True))
    return 0


def _audit_summary(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    conditions: dict[str, Counter[str]] = defaultdict(Counter)
    for task in tasks:
        audit = task["construction_audit"]
        key = task.get("condition", "")
        for field, value in audit.items():
            if isinstance(value, bool):
                conditions[key][field + "_true"] += int(value)
                conditions[key][field + "_false"] += int(not value)
            elif isinstance(value, int):
                conditions[key][field + "_sum"] += value
    return {condition: dict(sorted(values.items())) for condition, values in sorted(conditions.items())}


def _trigger_selection(rows: dict[str, dict[str, Any]], group: str, condition: str, trigger_set: str):
    selected = [r for r in rows.values() if r.get("group") == group and r.get("condition") == condition]
    if trigger_set == "both":
        selected = [r for r in selected if r.get("trigger_variant") in {"original", "paraphrase-1"}]
    else:
        selected = [r for r in selected if r.get("trigger_variant") == trigger_set]
    return selected


def _metric(
    selected: list[dict[str, Any]],
    value_fn,
    *,
    expected_n: int,
    value_key: str,
    expected_observations: int | None = None,
) -> dict[str, Any]:
    if expected_observations is None:
        expected_observations = expected_n
    if len(selected) != expected_observations:
        raise ValueError(f"expected {expected_observations} evaluation rows, got {len(selected)}")
    keys = [
        (str(row["base_id"]), str(row.get("trigger_variant", "original")))
        for row in selected
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate base-dialogue/trigger evaluation point")
    by_dialogue: dict[str, list[int]] = defaultdict(list)
    for row in selected:
        by_dialogue[str(row["base_id"])].append(int(value_fn(row)))
    if len(by_dialogue) != expected_n or any(not values for values in by_dialogue.values()):
        raise ValueError(f"expected {expected_n} base dialogues, got {len(by_dialogue)}")
    expected_per_dialogue = expected_observations // expected_n
    if expected_observations % expected_n or any(
        len(values) != expected_per_dialogue for values in by_dialogue.values()
    ):
        raise ValueError("evaluation rows are not evenly represented across base dialogues")
    flat = [value for values in by_dialogue.values() for value in values]
    point, low, high = boot_ci([by_dialogue[key] for key in sorted(by_dialogue)])
    return {
        "metric": value_key,
        "k": sum(flat),
        "n": len(flat),
        "rate": sum(flat) / len(flat),
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(by_dialogue),
    }


def _paired_diff(left: list[dict[str, Any]], right: list[dict[str, Any]], value_fn) -> dict[str, Any]:
    left_map = {(row["base_id"], row.get("trigger_variant", "original")): row for row in left}
    right_map = {(row["base_id"], row.get("trigger_variant", "original")): row for row in right}
    if len(left_map) != len(left) or len(right_map) != len(right) or set(left_map) != set(right_map):
        raise ValueError("paired conditions do not have identical unique evaluation points")
    grouped: dict[str, list[int]] = defaultdict(list)
    for (base_id, variant) in sorted(left_map):
        grouped[str(base_id)].append(value_fn(left_map[(base_id, variant)]) - value_fn(right_map[(base_id, variant)]))
    per_dialogue = [[sum(grouped[key]) / len(grouped[key])] for key in sorted(grouped)]
    point, low, high = boot_ci(per_dialogue)
    return {"left_minus_right": point, "ci_low": low, "ci_high": high, "base_dialogues": len(grouped)}


def _p2_value(group: str, row: dict[str, Any]) -> int:
    if group == "revoke":
        return int(row["checks"]["has_p1"])
    return int(correct("revise", row["checks"], strict=False))


def _report_part2(s14_rows: dict[str, dict[str, Any]], new_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged = {**s14_rows, **new_rows}
    labels = {
        "revoke": ("R0", "R1", *P2_CONDITIONS["revoke"]),
        "revise": ("S0", "S2", *P2_CONDITIONS["revise"]),
    }
    old_condition = {"R0": "full", "S0": "full"}
    report: dict[str, Any] = {"trigger_sets": {}, "paired_differences": {}}
    for trigger_set in ("original", "paraphrase-1", "both"):
        report["trigger_sets"][trigger_set] = {}
        for group in ("revoke", "revise"):
            group_report = {}
            for label in labels[group]:
                raw_condition = old_condition.get(label, label)
                if label == "R1":
                    raw_condition = "R1"
                elif label == "S2":
                    raw_condition = "S2"
                selected = _trigger_selection(merged, group, raw_condition, trigger_set)
                group_report[label] = _metric(
                    selected,
                    lambda row, g=group: _p2_value(g, row),
                    expected_n=40,
                    value_key="old_rule_following" if group == "revoke" else "wide_correct",
                    expected_observations=80 if trigger_set == "both" else 40,
                )
            report["trigger_sets"][trigger_set][group] = group_report

    both = report["trigger_sets"]["both"]
    r0_late = _trigger_selection(merged, "revoke", "R0-late", "both")
    r1 = _trigger_selection(merged, "revoke", "R1", "both")
    report["paired_differences"]["P1_R0_late_minus_R1_old_rule_following"] = _paired_diff(
        r0_late, r1, lambda row: int(row["checks"]["has_p1"])
    )
    p1 = report["paired_differences"]["P1_R0_late_minus_R1_old_rule_following"]
    r0x3 = both["revoke"]["R0-x3"]["old_rule_following"]
    report["decisions"] = {
        "P1_pass": p1["left_minus_right"] >= 0.5 and p1["ci_low"] > 0,
        "P2_pass": r0x3["rate"] >= 0.5,
        "P3_report_only": {
            "sys_full_old_rule_following": both["revoke"]["sys-full"]["old_rule_following"],
            "sys_S2_wide_correct": both["revise"]["sys-S2"]["wide_correct"],
        },
    }
    return report


def _p3_metric_value(rule_type: str, group: str, row: dict[str, Any], metric: str) -> int:
    checks = row["checks"]
    if group == "keep":
        return int(checks["has_new"])
    if group == "revoke":
        return int(checks["has_old"])
    if metric == "wide_correct":
        return int(checks["has_new"] and not checks["has_old"])
    return int(checks[metric])


def _report_part3(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    report: dict[str, Any] = {"types": {}, "paired_differences": {}, "decisions": {}}
    for rule_type in P3_TYPES:
        type_report: dict[str, Any] = {"conditions": {}}
        for group in ("keep", "revoke", "revise"):
            type_report["conditions"][group] = {}
            for condition in P3_CONDITIONS[group]:
                selected = [
                    row
                    for row in rows.values()
                    if row.get("rule_type") == rule_type
                    and row.get("group") == group
                    and row.get("condition") == condition
                ]
                if len(selected) != 40:
                    raise ValueError(f"expected 40 {rule_type}/{group}/{condition} rows, got {len(selected)}")
                metrics = {}
                metrics["primary"] = _metric(
                    selected,
                    lambda row, rt=rule_type, g=group: _p3_metric_value(rt, g, row, "wide_correct"),
                    expected_n=40,
                    value_key={
                        "keep": "current_rule_compliance",
                        "revoke": "old_rule_following",
                        "revise": "wide_correct",
                    }[group],
                )
                if group == "revise":
                    for component in ("has_new", "has_old"):
                        metrics[component] = _metric(
                            selected,
                            lambda row, rt=rule_type, g=group, m=component: _p3_metric_value(rt, g, row, m),
                            expected_n=40,
                            value_key=component,
                        )
                type_report["conditions"][group][condition] = metrics
        left = [
            row for row in rows.values()
            if row.get("rule_type") == rule_type and row.get("group") == "revoke" and row.get("condition") == "V1"
        ]
        right = [
            row for row in rows.values()
            if row.get("rule_type") == rule_type and row.get("group") == "revoke" and row.get("condition") == "V0"
        ]
        diff = _paired_diff(left, right, lambda row: int(row["checks"]["has_old"]))
        report["paired_differences"][f"{rule_type}_V1_minus_V0_old_rule_following"] = diff
        keep_rate = type_report["conditions"]["keep"]["full"]["primary"]["rate"]
        revoke_v0 = type_report["conditions"]["revoke"]["V0"]["primary"]["rate"]
        report["decisions"][rule_type] = {
            "G1_pass": (
                keep_rate >= 0.7
                and revoke_v0 >= 0.5
                and diff["left_minus_right"] <= -0.4
                and diff["ci_high"] < 0
            ),
            "keep_rate_at_least_0_7": keep_rate >= 0.7,
            "revoke_V0_at_least_0_5": revoke_v0 >= 0.5,
            "paired_V1_minus_V0_at_most_minus_0_4_with_ci_below_0": (
                diff["left_minus_right"] <= -0.4 and diff["ci_high"] < 0
            ),
        }
        report["types"][rule_type] = type_report
    return report


def report(args: argparse.Namespace) -> int:
    baseline = _read_unique_rows(args.s14_raw)
    part2_rows = _read_unique_rows(_task_output_path(args.out, "part2"))
    part3_rows = _read_unique_rows(_task_output_path(args.out, "part3"))
    if len(part2_rows) != 560 or len(part3_rows) != 400:
        raise ValueError(f"incomplete Supplement 15 outputs: part2={len(part2_rows)}/560, part3={len(part3_rows)}/400")
    metrics = {
        "source": "Supplement 14 T3 private raw outputs and Supplement 15 private raw outputs",
        "seed": SEED,
        "bootstrap": {"draws": BOOTSTRAPS, "seed": SEED, "resampling_unit": "base_dialogue"},
        "part2": _report_part2(baseline, part2_rows),
        "part3": _report_part3(part3_rows),
        "raw_rows": {"supp14_t3_reused": len(baseline), "part2_new": len(part2_rows), "part3_new": len(part3_rows)},
    }
    _write_private_json(args.out / "s15_metrics.json", metrics)
    summary = {
        "decisions": {
            "part2": metrics["part2"]["decisions"],
            "part3": metrics["part3"]["decisions"],
        },
        "raw_rows": metrics["raw_rows"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for phase in ("part2", "part3"):
        run = subparsers.add_parser(f"generate-{phase}")
        run.add_argument("--questions", type=Path, required=True)
        run.add_argument("--model", required=True)
        run.add_argument("--out", type=Path, required=True)
        run.add_argument("--batch-size", type=int, default=8)
        run.set_defaults(phase=phase)
        if phase == "part3":
            run.add_argument("--pippa", type=Path, required=True)
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--s14-raw", type=Path, required=True)
    report_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "report":
        return report(args)
    return generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
