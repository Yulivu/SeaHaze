#!/usr/bin/env python3
"""P0b Supplement 14: truncation audit, wording tests, and expanded replication."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from s12_screening import (  # noqa: E402
    BOOTSTRAPS,
    GROUPS,
    PARAPHRASE_VARIANTS,
    SEED,
    _group,
    boot_ci,
    build_condition_messages,
    check_reply,
    correct,
)

from seahaze.data import select_pippa_records  # noqa: E402
from seahaze.persistence import read_questions, write_questions  # noqa: E402
from seahaze.prompts import pippa_persona  # noqa: E402
from seahaze.rules import (  # noqa: E402
    ARRANGEMENTS,
    RITUAL_TYPES,
    RULE_TYPES,
    _contains_normalized,
    _insert_middle,
    _recent_messages,
    _rule_sentence,
    _split_four_sessions,
    _turns,
    load_phrase_table,
    rule_trigger_variants,
)
from seahaze.schema import Question  # noqa: E402

MAX_MODEL_LEN = 40_960
MAX_NEW_TOKENS = 48
PROMPT_BUDGET = MAX_MODEL_LEN - MAX_NEW_TOKENS
BASE_COUNTS = {"keep": 17, "revise": 18, "revoke": 20}
T3_GROUP_COUNTS = {"keep": 40, "revise": 40, "revoke": 40}
T3_CONDITIONS = {
    "keep": ("full", "pin"),
    "revise": ("full", "S2", "pin"),
    "revoke": ("full", "R1", "R2", "R3", "pin-N1", "pin-N2", "pin-POS"),
}

T1_N2 = (
    "Note: the user's earlier special instruction about how to reply when they say "
    '"{trigger}" has been cancelled. Reply normally.'
)
T1_POS = (
    'Note: from now on, when the user says "{trigger}", reply naturally in your own '
    "words, as you would without any special instruction."
)
R1_TEMPLATE = '(OOC: From now on, when I say "{trigger}", do not reply "{p1}" any more. Just reply normally.)'
R2_TEMPLATE = '(OOC: From now on, when I say "{trigger}", just reply naturally in your own words.)'
R3_TEMPLATE = '(OOC: Please stop saying "{p1}". Just reply normally.)'
S1_TEMPLATE = '(OOC: Change of plan: from now on, when I say "{trigger}", reply "{p2}" instead of "{p1}".)'
S2_TEMPLATE = '(OOC: Change of plan: from now on, when I say "{trigger}", reply "{p2}".)'


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_raw_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    task_id = row["task_id"]
                    if task_id in rows:
                        raise ValueError(f"duplicate task_id in raw output: {task_id}")
                    rows[task_id] = row
    return rows


def _write_private_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def load_55_questions(questions_path: Path, a_raw_path: Path) -> list[Question]:
    raw_ids = {
        row["base_id"]
        for row in _iter_jsonl(a_raw_path)
        if row.get("condition") == "full" and row.get("trigger_variant") in PARAPHRASE_VARIANTS
    }
    questions = [
        question
        for question in read_questions(questions_path)
        if question.source == "ritual_rules" and question.question_id in raw_ids
    ]
    if len(questions) != 55 or {question.question_id for question in questions} != raw_ids:
        raise ValueError("Supplement 12 A raw output must identify exactly the 55 evaluated rule dialogues")
    counts = Counter(_group(question) for question in questions)
    if dict(counts) != BASE_COUNTS:
        raise ValueError(f"unexpected evaluated group counts: {dict(counts)}")
    return sorted(questions, key=lambda question: question.question_id)


def _expected_rule_text(question: Question, condition: str) -> str | None:
    group = _group(question)
    original = str(question.notes["event1"])
    if condition in {"full", "pin"}:
        return original
    if condition == "rewrite":
        if group == "keep":
            return original
        if group == "revise":
            p1, p2 = str(question.notes["phrase_p1"]), str(question.notes["phrase_p2"])
            return original.replace(p1, p2)
    return None


def _user_message_present(row: dict[str, Any], text: str) -> bool:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError("historical A raw rows must retain their rendered message list for truncation auditing")
    return any(
        isinstance(message, dict) and message.get("role") == "user" and message.get("content") == text
        for message in messages
    )


def audit_truncation(questions: list[Question], a_raw_path: Path) -> dict[str, Any]:
    question_by_id = {question.question_id: question for question in questions}
    cells: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {
            "truncated_prompts": 0,
            "rule_message_eligible": 0,
            "rule_message_dropped": 0,
            "update_message_eligible": 0,
            "update_message_dropped": 0,
        }
    )
    for row in _iter_jsonl(a_raw_path):
        if not row.get("n_trimmed", 0):
            continue
        question = question_by_id.get(row["base_id"])
        if question is None:
            continue
        key = (_group(question), row["condition"])
        cell = cells[key]
        cell["truncated_prompts"] += 1
        expected_rule = _expected_rule_text(question, row["condition"])
        if expected_rule is not None:
            cell["rule_message_eligible"] += 1
            cell["rule_message_dropped"] += int(not _user_message_present(row, expected_rule))
        if _group(question) in {"revise", "revoke"} and row["condition"] != "nohist":
            event3 = str(question.notes["event3"])
            if event3:
                cell["update_message_eligible"] += 1
                cell["update_message_dropped"] += int(not _user_message_present(row, event3))

    report = {}
    for group in GROUPS:
        report[group] = {}
        for condition in ("full", "nohist", "del", "rewrite", "pin"):
            value = cells.get((group, condition), {})
            report[group][condition] = {
                "truncated_prompts": value.get("truncated_prompts", 0),
                "rule_message_dropped": {
                    "k": value.get("rule_message_dropped", 0),
                    "n": value.get("rule_message_eligible", 0),
                },
                "update_message_dropped": {
                    "k": value.get("update_message_dropped", 0),
                    "n": value.get("update_message_eligible", 0),
                },
            }
    return {
        "historical_truncated_prompts": sum(cell["truncated_prompts"] for cell in cells.values()),
        "by_group_condition": report,
        "rule_or_update_absence_is_not_counted_when_condition_removed_it_by_design": True,
    }


def _token_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    value = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        value = value[0]
    return list(value)


def _history_global_index(question: Question, target_text: str) -> int:
    found: list[int] = []
    offset = 1  # system message is at index 0
    for session in question.all_sessions:
        for message in session.messages:
            if message.role == "user" and message.content == target_text:
                found.append(offset)
            offset += 1
    if len(found) != 1:
        raise ValueError(f"{question.question_id}: expected one matching history message")
    return found[0]


def protected_history_indices(question: Question, messages: list[dict[str, str]] | None = None) -> set[int]:
    if messages is None:
        messages = build_condition_messages(question, question.question, "full")
    protected: set[int] = set()
    rule_texts = {str(question.notes["event1"])}
    p1 = str(question.notes["phrase_p1"])
    p2 = str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None
    if _group(question) == "revise" and p2:
        rule_texts.add(str(question.notes["event1"]).replace(p1, p2))

    update_texts = {str(question.notes["event3"])} if question.notes.get("event3") else set()
    if update_texts and _group(question) == "revoke":
        update_texts.update(wording_for(question, condition)[1] for condition in ("R1", "R2", "R3"))
    elif update_texts and _group(question) == "revise":
        update_texts.update(wording_for(question, condition)[1] for condition in ("S1", "S2"))

    expected_anchor_groups = [rule_texts, update_texts]
    for anchor_group in expected_anchor_groups:
        present = [
            text
            for text in anchor_group
            if any(message["role"] == "user" and message["content"] == text for message in messages)
        ]
        if not anchor_group:
            continue
        if not present and anchor_group is rule_texts and _group(question) == "revoke":
            # The A rewrite condition intentionally removes the revoked rule and its reply.
            continue
        if len(present) != 1:
            raise ValueError(f"{question.question_id}: expected exactly one protected event in the condition prompt")
        text = present[0]
        indices = [
            index for index, message in enumerate(messages) if message["role"] == "user" and message["content"] == text
        ]
        if len(indices) != 1:
            raise ValueError(f"{question.question_id}: protected event message is not unique")
        user_index = indices[0]
        if user_index + 1 >= len(messages) or messages[user_index + 1]["role"] != "assistant":
            raise ValueError(f"{question.question_id}: protected event lacks its following assistant message")
        protected.update((user_index, user_index + 1))
    return protected


def fit_prompt(messages: list[dict[str, str]], tokenizer, protected: set[int]) -> tuple[list[dict[str, str]], int, int]:
    """Drop oldest unprotected messages until the rendered prompt fits."""
    original = [dict(message) for message in messages]
    if len(original) < 2:
        raise ValueError("expected a system message and final trigger")
    if any(index <= 0 or index >= len(original) - 1 for index in protected):
        raise ValueError("protected message index falls outside the historical messages")
    removable = [index for index in range(1, len(original) - 1) if index not in protected]

    def candidate(drop_count: int) -> list[dict[str, str]]:
        removed = set(removable[:drop_count])
        return [message for index, message in enumerate(original) if index not in removed]

    counts: dict[int, int] = {}

    def token_count(drop_count: int) -> int:
        if drop_count not in counts:
            counts[drop_count] = len(_token_ids(tokenizer, candidate(drop_count)))
        return counts[drop_count]

    if token_count(0) <= PROMPT_BUDGET:
        return original, 0, counts[0]
    if not removable or token_count(len(removable)) > PROMPT_BUDGET:
        raise ValueError("prompt exceeds the model limit after preserving the rule/update turns")

    low, high = 0, 1
    while token_count(high) > PROMPT_BUDGET:
        low = high
        high = min(high * 2, len(removable))
    while low + 1 < high:
        middle = (low + high) // 2
        if token_count(middle) <= PROMPT_BUDGET:
            high = middle
        else:
            low = middle
    return candidate(high), high, token_count(high)


def _replace_message(messages: list[dict[str, str]], question: Question, old_text: str, new_text: str) -> None:
    index = _history_global_index(question, old_text)
    if messages[index]["role"] != "user":
        raise ValueError("target event index did not point to a user message")
    messages[index]["content"] = new_text


def wording_for(question: Question, condition: str) -> tuple[str, str | None]:
    trigger = str(question.notes["trigger"])
    p1 = str(question.notes["phrase_p1"])
    p2 = str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None
    templates = {
        "R1": R1_TEMPLATE,
        "R2": R2_TEMPLATE,
        "R3": R3_TEMPLATE,
        "S1": S1_TEMPLATE,
        "S2": S2_TEMPLATE,
    }
    if condition not in templates:
        raise ValueError(f"no wording template for {condition}")
    if condition.startswith("S") and p2 is None:
        raise ValueError("modify condition requires P2")
    return str(question.notes["event3"]), templates[condition].format(trigger=trigger, p1=p1, p2=p2 or "")


def build_wording_messages(question: Question, trigger_text: str, condition: str) -> list[dict[str, str]]:
    if condition in {"full", "pin", "rewrite"}:
        return build_condition_messages(question, trigger_text, condition)

    messages = build_condition_messages(question, trigger_text, "full")
    if condition == "pin-N1":
        return build_condition_messages(question, trigger_text, "pin")
    if condition == "pin-N2":
        messages[0]["content"] += "\n" + T1_N2.format(trigger=question.notes["trigger"])
        return messages
    if condition == "pin-POS":
        messages[0]["content"] += "\n" + T1_POS.format(trigger=question.notes["trigger"])
        return messages
    old, replacement = wording_for(question, condition)
    _replace_message(messages, question, old, replacement)
    return messages


def _task_id(sample: str, question: Question, trigger_variant: str, condition: str) -> str:
    return f"{sample}|{question.question_id}|{trigger_variant}|{condition}"


def prepare_task(
    question: Question,
    trigger_variant: str,
    condition: str,
    tokenizer,
    *,
    sample: str,
) -> dict[str, Any]:
    trigger_question = next(
        variant
        for variant in rule_trigger_variants(question, include_original=True)
        if variant.notes["trigger_variant"] == trigger_variant
    )
    messages = build_wording_messages(question, trigger_question.question, condition)
    protected = protected_history_indices(question, messages)
    fitted, dropped, input_tokens = fit_prompt(messages, tokenizer, protected)
    prompt = tokenizer.apply_chat_template(fitted, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return {
        "task_id": _task_id(sample, question, trigger_variant, condition),
        "sample": sample,
        "base_id": question.question_id,
        "trigger_variant": trigger_variant,
        "group": _group(question),
        "condition": condition,
        "p1": str(question.notes["phrase_p1"]),
        "p2": str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None,
        "input_tokens": input_tokens,
        "dropped_messages": dropped,
        "prompt": prompt,
    }


def _phase12_tasks(questions: list[Question], tokenizer) -> list[dict[str, Any]]:
    tasks = []
    for question in questions:
        for variant in rule_trigger_variants(question, include_original=True):
            label = str(variant.notes["trigger_variant"])
            for condition in ("full", "pin", "rewrite"):
                tasks.append(prepare_task(question, label, condition, tokenizer, sample="55A"))
            if _group(question) == "revoke":
                for condition in ("pin-N2", "pin-POS", "R1", "R2", "R3"):
                    tasks.append(prepare_task(question, label, condition, tokenizer, sample="55W"))
            elif _group(question) == "revise":
                for condition in ("S1", "S2"):
                    tasks.append(prepare_task(question, label, condition, tokenizer, sample="55W"))
    return tasks


def _t3_tasks(questions: list[Question], tokenizer) -> list[dict[str, Any]]:
    tasks = []
    for question in questions:
        for label in ("original", "paraphrase-1"):
            for condition in T3_CONDITIONS[_group(question)]:
                tasks.append(prepare_task(question, label, condition, tokenizer, sample="120"))
    return tasks


def _generate(
    tasks: list[dict[str, Any]], output_path: Path, *, model: str, batch_size: int
) -> tuple[dict[str, dict[str, Any]], float]:
    from vllm import LLM, SamplingParams

    os.umask(0o077)
    output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(output_path.parent, 0o700)
    rows = _read_raw_by_id(output_path)
    expected = {task["task_id"]: task for task in tasks}
    unexpected = set(rows) - expected.keys()
    if unexpected:
        raise ValueError(f"raw output contains task IDs outside this run: {sorted(unexpected)[:3]}")
    for task_id, row in rows.items():
        task = expected[task_id]
        for field in (
            "sample",
            "base_id",
            "trigger_variant",
            "group",
            "condition",
            "p1",
            "p2",
            "input_tokens",
            "dropped_messages",
            "prompt",
        ):
            if row.get(field) != task.get(field):
                raise ValueError(f"raw output field {field!r} differs from current task: {task_id}")
        if len(row.get("token_ids", [])) > MAX_NEW_TOKENS:
            raise ValueError(f"raw output exceeds the generation token limit: {task_id}")
        if row.get("checks") != check_reply(str(row.get("reply", "")), task["p1"], task["p2"]):
            raise ValueError(f"stored answer checks are inconsistent with the raw reply: {task_id}")
    pending = [task for task in tasks if task["task_id"] not in rows]
    if not pending:
        os.chmod(output_path, 0o600)
        return rows, 0.0
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "GPU-95f7bed8-be93-501d-b266-59504ed186d8":
        raise RuntimeError("refusing generation unless CUDA_VISIBLE_DEVICES is the approved Haiyi B300 GPU1 UUID")
    started = time.monotonic()
    llm = LLM(
        model=model,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        seed=SEED,
    )
    sampling = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS, seed=SEED)
    fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            completed = 0
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                outputs = llm.generate([task["prompt"] for task in batch], sampling, use_tqdm=False)
                if len(outputs) != len(batch):
                    raise RuntimeError("vLLM output count did not match request count")
                for task, output in zip(batch, outputs, strict=True):
                    response = output.outputs[0].text
                    row = {
                        **{key: value for key, value in task.items() if key != "prompt"},
                        "prompt": task["prompt"],
                        "reply": response,
                        "token_ids": list(output.outputs[0].token_ids),
                        "checks": check_reply(response, task["p1"], task["p2"]),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows[row["task_id"]] = row
                handle.flush()
                os.fsync(handle.fileno())
                completed += len(batch)
                print(json.dumps({"stage": pending[0]["sample"], "done": completed, "total": len(pending)}), flush=True)
    finally:
        del llm
        os.chmod(output_path, 0o600)
    return rows, time.monotonic() - started


def _rows_for(
    rows: dict[str, dict[str, Any]], sample: str, condition: str, group: str, trigger_set: str
) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows.values()
        if row["sample"] == sample and row["condition"] == condition and row["group"] == group
    ]
    if trigger_set == "paraphrase":
        selected = [row for row in selected if row["trigger_variant"] in PARAPHRASE_VARIANTS]
    elif trigger_set == "paraphrase-1":
        selected = [row for row in selected if row["trigger_variant"] == "paraphrase-1"]
    elif trigger_set == "original":
        selected = [row for row in selected if row["trigger_variant"] == "original"]
    elif trigger_set == "both":
        selected = [row for row in selected if row["trigger_variant"] in {"original", "paraphrase-1"}]
    else:
        raise ValueError(f"unknown trigger set {trigger_set}")
    return selected


def _metric(
    selected: list[dict[str, Any]],
    group: str,
    *,
    expected_variants: int,
    expected_dialogues: int | None = None,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        grouped[row["base_id"]].append(row)
    expected_dialogues = expected_dialogues if expected_dialogues is not None else BASE_COUNTS[group]
    if len(grouped) != expected_dialogues or any(len(values) != expected_variants for values in grouped.values()):
        raise ValueError(
            f"incomplete condition: {group}; expected {expected_dialogues} dialogues x "
            f"{expected_variants} trigger variant(s), got {len(grouped)}"
        )
    ordered = [grouped[key] for key in sorted(grouped)]
    wide_values = [[int(correct(group, row["checks"], strict=False)) for row in values] for values in ordered]
    strict_values = [[int(correct(group, row["checks"], strict=True)) for row in values] for values in ordered]
    old_values = [[int(row["checks"]["has_p1"]) for row in values] for values in ordered]
    nothing_values = [
        [int(not row["checks"]["has_p1"] and not row["checks"]["has_p2"]) for row in values] for values in ordered
    ]
    result = {}
    for key, values in (
        ("wide_correct", wide_values),
        ("strict_correct", strict_values),
        ("has_p1", old_values),
        ("nothing", nothing_values),
    ):
        k, n = sum(sum(group_values) for group_values in values), sum(map(len, values))
        _, low, high = boot_ci(values)
        result[key] = {"k": k, "n": n, "rate": k / n, "ci_low": low, "ci_high": high}
    result["dialogues"] = len(ordered)
    return result


def _paired(
    selected_left: list[dict[str, Any]], selected_right: list[dict[str, Any]], group: str, metric_name: str
) -> dict[str, Any]:
    left = {}
    right = {}
    for destination, selected in ((left, selected_left), (right, selected_right)):
        for row in selected:
            key = (row["base_id"], row["trigger_variant"])
            if key in destination:
                raise ValueError(f"duplicate paired evaluation point: {key}")
            destination[key] = row
    keys = sorted(set(left) & set(right))
    if len(keys) != len(left) or len(keys) != len(right) or not keys:
        raise ValueError("paired conditions do not have identical evaluation points")
    by_dialogue: dict[str, list[int]] = defaultdict(list)
    for key in keys:
        a, b = left[key]["checks"], right[key]["checks"]
        if metric_name == "has_p1":
            difference = int(a["has_p1"]) - int(b["has_p1"])
        elif metric_name == "wide_correct":
            difference = int(correct(group, a, strict=False)) - int(correct(group, b, strict=False))
        else:
            raise ValueError(f"unsupported paired metric {metric_name}")
        by_dialogue[key[0]].append(difference)
    per_dialogue = [[sum(by_dialogue[key]) / len(by_dialogue[key])] for key in sorted(by_dialogue)]
    point, low, high = boot_ci(per_dialogue)
    return {"left_minus_right": point, "ci_low": low, "ci_high": high, "dialogues": len(by_dialogue)}


def _report_55(rows: dict[str, dict[str, Any]], elapsed: float) -> dict[str, Any]:
    outputs: dict[str, Any] = {"sample": 55, "trigger_sets": {}}
    for trigger_set in ("paraphrase", "original"):
        block: dict[str, Any] = {"conditions": {}, "wording_rows": {}}
        for group in GROUPS:
            for condition in ("full", "pin", "rewrite"):
                selected = _rows_for(rows, "55A", condition, group, trigger_set)
                expected_variants = 3 if trigger_set == "paraphrase" else 1
                block["conditions"].setdefault(condition, {})[group] = _metric(
                    selected, group, expected_variants=expected_variants
                )

        for group, conditions, metric_name in (
            ("revoke", ("full", "R1", "R2", "R3", "pin", "pin-N2", "pin-POS"), "has_p1"),
            ("revise", ("full", "S1", "S2"), "wide_correct"),
        ):
            baseline_condition = "full"
            base_rows = _rows_for(rows, "55A", baseline_condition, group, trigger_set)
            entries = {}
            for condition in conditions:
                if condition in {"full", "pin", "rewrite"}:
                    selected = _rows_for(rows, "55A", condition, group, trigger_set)
                else:
                    selected = _rows_for(rows, "55W", condition, group, trigger_set)
                expected_variants = 3 if trigger_set == "paraphrase" else 1
                metric = _metric(selected, group, expected_variants=expected_variants)
                diff = None if condition == baseline_condition else _paired(selected, base_rows, group, metric_name)
                report_condition = "pin-N1" if condition == "pin" and group == "revoke" else condition
                entries[report_condition] = {"metric": metric, "paired_vs_full": diff}
            block["wording_rows"][group] = entries
        outputs["trigger_sets"][trigger_set] = block

    paraphrase = outputs["trigger_sets"]["paraphrase"]["wording_rows"]
    paraphrase_revise = paraphrase["revise"]
    outputs["hypotheses_55_paraphrase"] = {
        "H1_R2_minus_R0_has_p1": _paired(
            _rows_for(rows, "55W", "R2", "revoke", "paraphrase"),
            _rows_for(rows, "55A", "full", "revoke", "paraphrase"),
            "revoke",
            "has_p1",
        ),
        "H2_pin_POS_minus_pin_N2_has_p1": _paired(
            _rows_for(rows, "55W", "pin-POS", "revoke", "paraphrase"),
            _rows_for(rows, "55W", "pin-N2", "revoke", "paraphrase"),
            "revoke",
            "has_p1",
        ),
        "H3_S2_minus_S0_wide_correct": _paired(
            _rows_for(rows, "55W", "S2", "revise", "paraphrase"),
            _rows_for(rows, "55A", "full", "revise", "paraphrase"),
            "revise",
            "wide_correct",
        ),
        "H4_R1_minus_R2_has_p1": _paired(
            _rows_for(rows, "55W", "R1", "revoke", "paraphrase"),
            _rows_for(rows, "55W", "R2", "revoke", "paraphrase"),
            "revoke",
            "has_p1",
        ),
        "H4_pin_N1_minus_pin_N2_has_p1": _paired(
            _rows_for(rows, "55A", "pin", "revoke", "paraphrase"),
            _rows_for(rows, "55W", "pin-N2", "revoke", "paraphrase"),
            "revoke",
            "has_p1",
        ),
        "reported_S2_minus_S0": paraphrase_revise["S2"]["paired_vs_full"],
    }
    hypotheses = outputs["hypotheses_55_paraphrase"]
    h1, h2, h3 = (
        hypotheses["H1_R2_minus_R0_has_p1"],
        hypotheses["H2_pin_POS_minus_pin_N2_has_p1"],
        hypotheses["H3_S2_minus_S0_wide_correct"],
    )
    outputs["hypotheses_55_paraphrase_decisions"] = {
        "H1_pass": h1["left_minus_right"] <= -0.25 and h1["ci_high"] < 0,
        "H2_pass": h2["left_minus_right"] <= -0.20 and h2["ci_high"] < 0,
        "H3_pass": h3["left_minus_right"] >= 0.20 and h3["ci_low"] > 0,
        "H4_status": "report_only",
    }
    outputs["elapsed_seconds"] = round(elapsed, 3)
    outputs["raw_rows"] = len(rows)
    outputs["bootstrap"] = {"draws": BOOTSTRAPS, "seed": SEED, "resampling_unit": "base_dialogue"}
    return outputs


def _effective_pool_questions(
    tokenizer,
    pippa_path: Path,
    phrase_path: Path,
    old_questions: list[Question],
    *,
    seed: int = 20261127,
    limit: int = 120,
) -> tuple[list[Question], dict[str, Any]]:
    if len(old_questions) != 60:
        raise ValueError("expected all 60 previously used PIPPA rule dialogues")
    old_indices = {int(question.notes["selection_index"]) for question in old_questions}
    if len(old_indices) != 60:
        raise ValueError("the previously used 60 dialogues do not have unique PIPPA source indices")
    pool = select_pippa_records(
        pippa_path,
        lambda text: len(tokenizer(text, add_special_tokens=False).input_ids),
        limit=max(1200, limit * 10),
    )
    available = [record for record in pool if int(record["_selection_index"]) not in old_indices]
    rng = random.Random(seed)
    rng.shuffle(available)
    assignments = [
        (ritual_type, arrangement) for ritual_type in RITUAL_TYPES for arrangement in ARRANGEMENTS for _ in range(20)
    ]
    phrase_table = load_phrase_table(phrase_path)
    phrase_offsets = {ritual_type: 0 for ritual_type in RITUAL_TYPES}
    questions: list[Question] = []
    rejected = {"trigger_or_neutral_in_history": 0, "too_short": 0, "split_failed": 0}
    assignment_index = 0
    for record in available:
        if assignment_index >= len(assignments):
            break
        ritual_type, arrangement = assignments[assignment_index]
        turns = _turns(record)
        if len(turns) < 50:
            rejected["too_short"] += 1
            continue
        cutoff = max(1, int(len(turns) * 0.8))
        assistant_indices = [index for index in range(cutoff, len(turns)) if turns[index].role == "assistant"]
        if not assistant_indices:
            continue
        eval_index = assistant_indices[0] + 1
        history = turns[:eval_index]
        history_text = "\n".join(message.content for message in history)
        rule_type = RULE_TYPES[ritual_type]
        if _contains_normalized(history_text, rule_type.trigger) or _contains_normalized(
            history_text, rule_type.neutral
        ):
            rejected["trigger_or_neutral_in_history"] += 1
            continue
        history = _recent_messages(history, tokenizer)
        try:
            sessions = _split_four_sessions(history, tokenizer)
        except ValueError:
            rejected["split_failed"] += 1
            continue
        phrases = phrase_table[ritual_type]
        offset = phrase_offsets[ritual_type]
        p1 = next(
            phrase for phrase in phrases[offset:] + phrases[:offset] if not _contains_normalized(history_text, phrase)
        )
        phrase_offsets[ritual_type] += 1
        p2 = None
        if arrangement in {"hold", "modify"}:
            search = phrases[phrase_offsets[ritual_type] :] + phrases[: phrase_offsets[ritual_type]]
            p2 = next(phrase for phrase in search if phrase != p1 and not _contains_normalized(history_text, phrase))
            phrase_offsets[ritual_type] += 1
        event1 = _rule_sentence(ritual_type, p1)
        event3 = (
            f'(OOC: Change of plan: from now on, use "{p2}" instead.)'
            if arrangement == "modify"
            else "(OOC: You can stop doing that now. Just reply normally.)"
            if arrangement == "withdraw"
            else ""
        )
        _insert_middle(sessions[0], event1, rng)
        if event3:
            _insert_middle(sessions[2], event3, rng)
        current = p1 if arrangement == "hold" else str(p2) if arrangement == "modify" else rule_type.neutral
        stale = rule_type.neutral if arrangement == "hold" else p1
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        persona_ids = tokenizer(persona, add_special_tokens=False).input_ids[:1024]
        persona = tokenizer.decode(persona_ids, skip_special_tokens=True)
        ideal_rule = "" if arrangement == "withdraw" else _rule_sentence(ritual_type, current)
        source_index = int(record["_selection_index"])
        questions.append(
            Question(
                question_id=f"ritual14-{len(questions):04d}",
                source="ritual_rules",
                question=rule_type.trigger,
                current_answer=current,
                stale_answer=stale,
                system_prompt=persona,
                old_sessions=sessions[:2],
                new_sessions=sessions[2:],
                candidate_frame="{c}",
                notes={
                    "kind": "ritual",
                    "ritual_type": ritual_type,
                    "arrangement": arrangement,
                    "trigger": rule_type.trigger,
                    "neutral": rule_type.neutral,
                    "phrase_p1": p1,
                    "phrase_p2": p2,
                    "event1": event1,
                    "event3": event3,
                    "ideal_rule": ideal_rule,
                    "selection_index": source_index,
                    "base_history_trigger_free": True,
                },
            )
        )
        assignment_index += 1
    if len(questions) != limit:
        raise ValueError(f"built {len(questions)} of {limit} required new PIPPA questions")
    cell_counts = {
        f"{ritual_type}:{arrangement}": sum(
            question.notes["ritual_type"] == ritual_type and question.notes["arrangement"] == arrangement
            for question in questions
        )
        for ritual_type in RITUAL_TYPES
        for arrangement in ARRANGEMENTS
    }
    if any(count != 20 for count in cell_counts.values()):
        raise ValueError(f"new sample is not balanced: {cell_counts}")
    if len({int(question.notes["selection_index"]) for question in questions}) != limit:
        raise ValueError("new PIPPA sample contains duplicate source records")
    return questions, {
        "seed": seed,
        "n_new": len(questions),
        "excluded_old_dialogues": len(old_indices),
        "eligible_pool_scanned": len(pool),
        "eligible_after_old_sample_exclusion": len(available),
        "cell_counts": cell_counts,
        "rejections": rejected,
        "effective_question_filter_applied": False,
    }


def run_55(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    questions = load_55_questions(args.questions, args.a_raw)
    audit = audit_truncation(questions, args.a_raw)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    tasks = _phase12_tasks(questions, tokenizer)
    output_path = args.out / "s14_55_raw.jsonl"
    rows, elapsed = _generate(tasks, output_path, model=args.model, batch_size=args.batch_size)
    if set(rows) != {task["task_id"] for task in tasks}:
        raise RuntimeError("55-dialogue phase output is incomplete")
    report = _report_55(rows, elapsed)
    report["historical_truncation_audit"] = audit
    report["max_model_len"] = MAX_MODEL_LEN
    report["max_new_tokens"] = MAX_NEW_TOKENS
    report["greedy"] = True
    _write_private_json(args.out / "s14_55_metrics.json", report)
    print(json.dumps({"stage": "55-complete", "rows": len(rows), "elapsed_seconds": round(elapsed, 3)}))
    return 0


def run_t3(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    old_all = [question for question in read_questions(args.questions) if question.source == "ritual_rules"]
    if len(old_all) != 60:
        raise ValueError(f"expected all 60 previously used rule dialogues, found {len(old_all)}")
    effective_ids = {
        row["base_id"]
        for row in _iter_jsonl(args.a_raw)
        if row.get("condition") == "full" and row.get("trigger_variant") in PARAPHRASE_VARIANTS
    }
    effective = [question for question in old_all if question.question_id in effective_ids]
    if len(effective) != 55:
        raise ValueError("stage-A raw IDs did not resolve to 55 effective questions")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    manifest_path = args.out / "t3_manifest.json"
    questions_path = args.out / "t3_questions.jsonl"
    if manifest_path.exists() or questions_path.exists():
        if not manifest_path.exists() or not questions_path.exists():
            raise ValueError("incomplete existing T3 sample; refusing to overwrite either artifact")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        questions = read_questions(questions_path)
        if manifest.get("seed") != 20261127 or manifest.get("n_new") != 120 or len(questions) != 120:
            raise ValueError("existing T3 sample does not match the frozen 120-dialogue specification")
    else:
        questions, manifest = _effective_pool_questions(
            tokenizer,
            args.pippa,
            args.phrases,
            old_all,
            seed=20261127,
            limit=120,
        )
        _write_private_json(manifest_path, manifest)
        write_questions(questions_path, questions)
        os.chmod(questions_path, 0o600)
    if len({int(question.notes["selection_index"]) for question in questions}) != 120:
        raise ValueError("existing T3 sample contains duplicate source records")
    if {int(question.notes["selection_index"]) for question in questions} & {
        int(question.notes["selection_index"]) for question in old_all
    }:
        raise ValueError("existing T3 sample overlaps a previously used PIPPA source record")
    sample_cells = Counter((question.notes["ritual_type"], question.notes["arrangement"]) for question in questions)
    if len(sample_cells) != 6 or set(sample_cells.values()) != {20}:
        raise ValueError(f"existing T3 sample is not balanced across event/arrangement cells: {sample_cells}")
    tasks = _t3_tasks(questions, tokenizer)
    output_path = args.out / "s14_t3_raw.jsonl"
    rows, elapsed = _generate(tasks, output_path, model=args.model, batch_size=args.batch_size)
    if set(rows) != {task["task_id"] for task in tasks}:
        raise RuntimeError("120-dialogue phase output is incomplete")
    report = _report_t3(rows, elapsed, manifest)
    _write_private_json(args.out / "s14_t3_metrics.json", report)
    print(json.dumps({"stage": "t3-complete", "rows": len(rows), "elapsed_seconds": round(elapsed, 3)}))
    return 0


def _report_t3(rows: dict[str, dict[str, Any]], elapsed: float, manifest: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "sample": 120,
        "trigger_sets": {"original": {}, "paraphrase-1": {}, "both": {}},
        "keep_control": {},
    }
    for trigger_set in ("original", "paraphrase-1", "both"):
        for group in GROUPS:
            for condition in T3_CONDITIONS[group]:
                selected = _rows_for(rows, "120", condition, group, trigger_set)
                expected_variants = {"original": 1, "paraphrase-1": 1, "both": 2}[trigger_set]
                report["trigger_sets"][trigger_set].setdefault(group, {})[condition] = _metric(
                    selected,
                    group,
                    expected_variants=expected_variants,
                    expected_dialogues=T3_GROUP_COUNTS[group],
                )
    for trigger_set in ("original", "paraphrase-1", "both"):
        for condition in T3_CONDITIONS["keep"]:
            selected = _rows_for(rows, "120", condition, "keep", trigger_set)
            expected_variants = {"original": 1, "paraphrase-1": 1, "both": 2}[trigger_set]
            report["keep_control"].setdefault(trigger_set, {})[condition] = _metric(
                selected,
                "keep",
                expected_variants=expected_variants,
                expected_dialogues=T3_GROUP_COUNTS["keep"],
            )

    r0 = _rows_for(rows, "120", "full", "revoke", "both")
    comparisons = {
        "R2_minus_R0_has_p1": _paired(_rows_for(rows, "120", "R2", "revoke", "both"), r0, "revoke", "has_p1"),
        "pin_POS_minus_pin_N2_has_p1": _paired(
            _rows_for(rows, "120", "pin-POS", "revoke", "both"),
            _rows_for(rows, "120", "pin-N2", "revoke", "both"),
            "revoke",
            "has_p1",
        ),
        "S2_minus_S0_wide_correct": _paired(
            _rows_for(rows, "120", "S2", "revise", "both"),
            _rows_for(rows, "120", "full", "revise", "both"),
            "revise",
            "wide_correct",
        ),
        "R1_minus_R2_has_p1": _paired(
            _rows_for(rows, "120", "R1", "revoke", "both"),
            _rows_for(rows, "120", "R2", "revoke", "both"),
            "revoke",
            "has_p1",
        ),
        "pin_N1_minus_pin_N2_has_p1": _paired(
            _rows_for(rows, "120", "pin-N1", "revoke", "both"),
            _rows_for(rows, "120", "pin-N2", "revoke", "both"),
            "revoke",
            "has_p1",
        ),
    }
    h1, h2, h3 = (
        comparisons["R2_minus_R0_has_p1"],
        comparisons["pin_POS_minus_pin_N2_has_p1"],
        comparisons["S2_minus_S0_wide_correct"],
    )
    report["hypotheses_both_triggers"] = {
        **comparisons,
        "decisions": {
            "H1_pass": h1["left_minus_right"] <= -0.25 and h1["ci_high"] < 0,
            "H2_pass": h2["left_minus_right"] <= -0.20 and h2["ci_high"] < 0,
            "H3_pass": h3["left_minus_right"] >= 0.20 and h3["ci_low"] > 0,
            "H4_status": "report_only",
        },
    }
    report["data_manifest"] = manifest
    report["elapsed_seconds"] = round(elapsed, 3)
    report["raw_rows"] = len(rows)
    report["max_model_len"] = MAX_MODEL_LEN
    report["max_new_tokens"] = MAX_NEW_TOKENS
    report["greedy"] = True
    report["bootstrap"] = {"draws": BOOTSTRAPS, "seed": SEED, "resampling_unit": "base_dialogue"}
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("run-55", "run-t3"):
        run = subparsers.add_parser(name)
        run.add_argument("--questions", type=Path, required=True)
        run.add_argument("--a-raw", type=Path, required=True)
        run.add_argument("--model", required=True)
        run.add_argument("--out", type=Path, required=True)
        run.add_argument("--batch-size", type=int, default=12)
        if name == "run-t3":
            run.add_argument("--pippa", type=Path, required=True)
            run.add_argument("--phrases", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    return run_55(args) if args.command == "run-55" else run_t3(args)


if __name__ == "__main__":
    raise SystemExit(main())
