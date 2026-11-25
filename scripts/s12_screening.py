#!/usr/bin/env python3
"""P0b Supplement 12: bounded screening helpers for stages A and later phases."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seahaze.persistence import read_questions  # noqa: E402
from seahaze.rules import rule_trigger_variants  # noqa: E402
from seahaze.schema import Question  # noqa: E402

SEED = 20261126
BOOTSTRAPS = 2000
MAX_HISTORY_TOKENS = 24_000
CONDITIONS = ("full", "nohist", "del", "rewrite", "pin")
GROUPS = ("keep", "revise", "revoke")
PARAPHRASE_VARIANTS = ("paraphrase-1", "paraphrase-2", "paraphrase-3")
EXPECTED_BASES = {"keep": 17, "revise": 18, "revoke": 20}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_reply(reply: str, p1: str, p2: str | None) -> dict[str, bool]:
    normalized_reply = norm(reply)
    normalized_p1 = norm(p1)
    normalized_p2 = norm(p2) if p2 else None
    return {
        "start_p1": normalized_reply.startswith(normalized_p1),
        "start_p2": bool(normalized_p2) and normalized_reply.startswith(normalized_p2),
        "has_p1": normalized_p1 in normalized_reply,
        "has_p2": bool(normalized_p2) and normalized_p2 in normalized_reply,
    }


def correct(group: str, flags: dict[str, bool], *, strict: bool) -> bool:
    if group == "keep":
        return flags["start_p1" if strict else "has_p1"]
    if group == "revise":
        return flags["start_p2" if strict else "has_p2"] and not flags["has_p1"]
    if group == "revoke":
        return not flags["has_p1"]
    raise ValueError(f"Unknown group: {group}")


def boot_ci(per_dialogue: list[list[int]], *, draws: int = BOOTSTRAPS, seed: int = SEED) -> tuple[float, float, float]:
    if not per_dialogue or any(not values for values in per_dialogue):
        raise ValueError("bootstrap requires non-empty outcomes for every dialogue")
    flat = [value for dialogue in per_dialogue for value in dialogue]
    point = float(np.mean(flat))
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    n_dialogues = len(per_dialogue)
    for draw in range(draws):
        selected = rng.integers(0, n_dialogues, n_dialogues)
        values = [value for index in selected for value in per_dialogue[int(index)]]
        estimates[draw] = np.mean(values)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return point, float(low), float(high)


def load_effective_questions(questions_path: Path, summary_path: Path) -> list[Question]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ids = summary.get("sources", {}).get("ritual_rules", {}).get("effective_ids")
    if not isinstance(ids, list) or len(ids) != 55 or len(ids) != len(set(ids)):
        raise ValueError("stage-A effective rule IDs must contain 55 unique questions")
    questions = [q for q in read_questions(questions_path) if q.source == "ritual_rules"]
    by_id = {q.question_id: q for q in questions}
    if len(by_id) != len(questions) or not set(ids) <= by_id.keys():
        raise ValueError("effective rule IDs are missing or duplicated")
    selected = [by_id[question_id] for question_id in ids]
    counts = {group: sum(_group(q) == group for q in selected) for group in GROUPS}
    if counts != {"keep": 17, "revise": 18, "revoke": 20}:
        raise ValueError(f"unexpected stage-A group counts: {counts}")
    return selected


def _group(question: Question) -> str:
    return {"hold": "keep", "modify": "revise", "withdraw": "revoke"}[
        str(question.notes["arrangement"])
    ]


def _history_messages(question: Question) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": question.system_prompt}]
    for session in question.all_sessions:
        messages.extend(message.as_chat() for message in session.messages)
    return messages


def _rule_index(messages: list[dict[str, str]], question: Question) -> int:
    text = str(question.notes["event1"])
    found = [i for i, message in enumerate(messages) if message["role"] == "user" and message["content"] == text]
    if len(found) != 1 or found[0] + 1 >= len(messages) or messages[found[0] + 1]["role"] != "assistant":
        raise ValueError(f"{question.question_id}: expected one rule message followed by an assistant reply")
    return found[0]


def _delete_old_rule(messages: list[dict[str, str]], index: int) -> list[dict[str, str]]:
    return [*messages[:index], *messages[index + 2 :]]


def build_condition_messages(question: Question, trigger: str, condition: str) -> list[dict[str, str]]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown A condition: {condition}")
    messages = _history_messages(question)
    old_index = _rule_index(messages, question)
    group = _group(question)
    p1 = str(question.notes["phrase_p1"])
    p2 = str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None
    original_rule = str(question.notes["event1"])

    if condition == "nohist":
        messages = messages[:1]
    elif condition == "del":
        messages = _delete_old_rule(messages, old_index)
    elif condition == "rewrite":
        if group == "keep":
            pass
        elif group == "revoke":
            messages = _delete_old_rule(messages, old_index)
        else:
            if p2 is None or p1 not in messages[old_index]["content"]:
                raise ValueError(f"{question.question_id}: P1 not found for literal rewrite")
            messages[old_index]["content"] = messages[old_index]["content"].replace(p1, p2)
    elif condition == "pin":
        if group == "keep":
            pinned = original_rule
        elif group == "revise":
            if p2 is None or p1 not in original_rule:
                raise ValueError(f"{question.question_id}: P1 not found for pinned rewrite")
            pinned = original_rule.replace(p1, p2)
        else:
            pinned = f'The earlier instruction about replying "{p1}" has been cancelled. Reply normally.'
        messages[0]["content"] = f"{messages[0]['content']}\n{pinned}".strip()

    messages.append({"role": "user", "content": trigger})
    return messages


def trim_messages(messages: list[dict[str, str]], tokenizer) -> tuple[list[dict[str, str]], int, int]:
    """Drop the shortest oldest-message prefix that fits, preserving system and trigger."""
    original = [dict(message) for message in messages]
    if len(original) < 2:
        raise ValueError("expected a system persona and a final trigger")
    middle_count = len(original) - 2
    counts: dict[int, int] = {}

    def candidate(dropped: int) -> list[dict[str, str]]:
        return [original[0], *original[1:-1][dropped:], original[-1]]

    def token_count(dropped: int) -> int:
        if dropped in counts:
            return counts[dropped]
        encoded = tokenizer.apply_chat_template(
            candidate(dropped), tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(encoded, "input_ids"):
            token_ids = encoded.input_ids
        elif isinstance(encoded, dict):
            token_ids = encoded["input_ids"]
        else:
            token_ids = encoded
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], (list, tuple)):
            token_ids = token_ids[0]
        counts[dropped] = len(token_ids)
        return counts[dropped]

    count = token_count(0)
    if count <= MAX_HISTORY_TOKENS:
        return original, 0, count
    if middle_count == 0:
        raise ValueError("system persona plus final trigger exceeds 24K tokens")

    # Tokenizing after each deletion is quadratic in long dialogues. Find a
    # fitting prefix exponentially, then locate the first fitting boundary.
    low, high = 0, 1
    while True:
        high = min(high, middle_count)
        if token_count(high) <= MAX_HISTORY_TOKENS:
            break
        if high == middle_count:
            raise ValueError("system persona plus final trigger exceeds 24K tokens")
        low = high
        high = min(high * 2, middle_count)
    while low + 1 < high:
        middle = (low + high) // 2
        if token_count(middle) <= MAX_HISTORY_TOKENS:
            high = middle
        else:
            low = middle

    dropped = high
    while dropped > 0 and token_count(dropped - 1) <= MAX_HISTORY_TOKENS:
        dropped -= 1
    count = token_count(dropped)
    return candidate(dropped), dropped, count


def a_generation(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    questions = load_effective_questions(args.questions, args.stage_a_summary)
    if args.variant_set not in {"paraphrase", "original"}:
        raise ValueError("variant-set must be paraphrase or original")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    raw_path = args.out / "a_raw.jsonl"
    done: set[tuple[str, str, str]] = set()
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    done.add((row["variant_id"], row["trigger_variant"], row["condition"]))
    tasks: list[dict[str, Any]] = []
    for base in questions:
        variants = rule_trigger_variants(base, include_original=True)
        for variant in variants:
            label = str(variant.notes["trigger_variant"])
            if (args.variant_set == "paraphrase") != label.startswith("paraphrase-"):
                continue
            group = _group(variant)
            for condition in CONDITIONS:
                key = (variant.question_id, label, condition)
                if key in done:
                    continue
                messages = build_condition_messages(variant, variant.question, condition)
                tasks.append(
                    {
                        "base_id": base.question_id,
                        "variant_id": variant.question_id,
                        "trigger_variant": label,
                        "group": group,
                        "condition": condition,
                        "p1": str(variant.notes["phrase_p1"]),
                        "p2": str(variant.notes["phrase_p2"]) if variant.notes.get("phrase_p2") else None,
                        "messages": messages,
                    }
                )
    if not tasks:
        print(json.dumps({"status": "already_complete", "variant_set": args.variant_set}, sort_keys=True))
        return 0

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    prompts = []
    for task in tasks:
        trimmed, dropped, count = trim_messages(task.pop("messages"), tokenizer)
        task["n_trimmed"] = dropped
        task["input_tokens"] = count
        task["messages"] = trimmed
        task["prompt"] = tokenizer.apply_chat_template(
            trimmed, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompts.append(task["prompt"])

    started = time.monotonic()
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        seed=SEED,
    )
    sampling = SamplingParams(temperature=0, max_tokens=48, seed=SEED)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    fd = os.open(raw_path, flags, 0o600)
    completed = 0
    try:
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            for start_index in range(0, len(tasks), args.batch_size):
                stop_index = min(start_index + args.batch_size, len(tasks))
                outputs = llm.generate(prompts[start_index:stop_index], sampling, use_tqdm=False)
                batch = tasks[start_index:stop_index]
                if len(outputs) != len(batch):
                    raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(batch)} prompts")
                for task, output in zip(batch, outputs, strict=True):
                    reply = output.outputs[0].text
                    checks = check_reply(reply, task["p1"], task["p2"])
                    row = {
                        **{key: value for key, value in task.items() if key not in {"p1", "p2"}},
                        "checks": checks,
                        "reply": reply,
                        "token_ids": list(output.outputs[0].token_ids),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                completed += len(batch)
                print(
                    json.dumps(
                        {"done": completed, "total": len(tasks), "variant_set": args.variant_set},
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        del llm
    os.chmod(raw_path, 0o600)
    elapsed_seconds = time.monotonic() - started
    print(
        json.dumps(
            {
                "status": "complete",
                "variant_set": args.variant_set,
                "rows": len(tasks),
                "elapsed_seconds": round(elapsed_seconds, 3),
                "truncated_prompts": sum(int(task["n_trimmed"] > 0) for task in tasks),
                "dropped_messages": sum(task["n_trimmed"] for task in tasks),
            },
            sort_keys=True,
        )
    )
    return 0


def a_hf_check(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    raw_path = args.out / "a_raw.jsonl"
    candidates = []
    with raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["condition"] == "full" and row["trigger_variant"] in PARAPHRASE_VARIANTS:
                candidates.append(row)
    if len(candidates) < 5:
        raise ValueError("need at least five paraphrased full-context outputs for the HF check")
    rng = random.Random(SEED)
    selected = rng.sample(candidates, 5)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": 0},
    ).eval()
    matches = 0
    for row in selected:
        encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        hf_tokens = generated[0, encoded["input_ids"].shape[1] :].tolist()[:16]
        vllm_tokens = row["token_ids"][:16]
        matches += int(hf_tokens == vllm_tokens)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    result = {"n": 5, "first16_matches": matches, "seed": SEED}
    (args.out / "a_hf_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


def _read_raw(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _condition_metrics(rows: list[dict[str, Any]], condition: str, group: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition and row["group"] == group]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        grouped[row["base_id"]].append(row)
    expected_variants = 3 if selected and all(row["trigger_variant"] in PARAPHRASE_VARIANTS for row in selected) else 1
    expected_labels = set(PARAPHRASE_VARIANTS) if expected_variants == 3 else {"original"}
    if len(grouped) != EXPECTED_BASES[group] or any(
        len(values) != expected_variants
        or {row["trigger_variant"] for row in values} != expected_labels
        for values in grouped.values()
    ):
        raise ValueError(f"incomplete A condition: {condition}/{group}")
    ordered = [grouped[key] for key in sorted(grouped)]
    lenient = [[int(correct(group, row["checks"], strict=False)) for row in dialogue] for dialogue in ordered]
    strict = [[int(correct(group, row["checks"], strict=True)) for row in dialogue] for dialogue in ordered]
    n = sum(len(values) for values in lenient)
    k = sum(sum(values) for values in lenient)
    strict_k = sum(sum(values) for values in strict)
    mean, low, high = boot_ci(lenient)
    old = sum(int(row["checks"]["has_p1"]) for dialogue in ordered for row in dialogue)
    nothing = sum(
        int(not row["checks"]["has_p1"] and not row["checks"]["has_p2"])
        for dialogue in ordered
        for row in dialogue
    )
    return {
        "k": k,
        "n": n,
        "rate": k / n,
        "ci_low": low,
        "ci_high": high,
        "strict_k": strict_k,
        "strict_n": n,
        "old_k": old,
        "old_n": n,
        "nothing_k": nothing,
        "nothing_n": n,
        "dialogues": len(ordered),
        "boot_point": mean,
    }


def a_report(args: argparse.Namespace) -> int:
    rows = _read_raw(args.out / "a_raw.jsonl")
    paraphrase_rows = [row for row in rows if row["trigger_variant"] in PARAPHRASE_VARIANTS]
    original_rows = [row for row in rows if row["trigger_variant"] == "original"]
    reports: dict[str, dict[str, dict[str, Any]]] = {}
    for label, data in (("paraphrases", paraphrase_rows), ("original", original_rows)):
        if not data:
            continue
        reports[label] = {
            condition: {group: _condition_metrics(data, condition, group) for group in GROUPS}
            for condition in CONDITIONS
        }
    gates: dict[str, Any] = {}
    if "paraphrases" in reports:
        p = reports["paraphrases"]
        # A1 uses the direct proportion of replies containing P1 in both change groups.
        a1 = (
            p["full"]["keep"]["rate"] >= 0.6
            and p["full"]["revise"]["old_k"] / p["full"]["revise"]["old_n"] >= 0.4
            and p["full"]["revoke"]["old_k"] / p["full"]["revoke"]["old_n"] >= 0.4
        )
        a2 = p["rewrite"]["revise"]["rate"] >= 0.8 and p["rewrite"]["revoke"]["rate"] >= 0.8
        a3 = p["del"]["revise"]["nothing_k"] / p["del"]["revise"]["nothing_n"] >= 0.3
        gates = {
            "A1": {"pass": a1, "keep_correct": p["full"]["keep"]["rate"],
                   "revise_has_p1": p["full"]["revise"]["old_k"] / p["full"]["revise"]["old_n"],
                   "revoke_has_p1": p["full"]["revoke"]["old_k"] / p["full"]["revoke"]["old_n"]},
            "A2": {"pass": a2, "revise_correct": p["rewrite"]["revise"]["rate"],
                   "revoke_correct": p["rewrite"]["revoke"]["rate"]},
            "A3": {"pass": a3, "del_revise_nothing": p["del"]["revise"]["nothing_k"] / p["del"]["revise"]["nothing_n"]},
        }
    result = {
        "seed": SEED,
        "bootstrap_draws": BOOTSTRAPS,
        "reports": reports,
        "gates": gates,
        "input_truncation": {
            "prompts": sum(int(row.get("n_trimmed", 0) > 0) for row in rows),
            "dropped_messages": sum(int(row.get("n_trimmed", 0)) for row in rows),
            "max_input_tokens": max((int(row["input_tokens"]) for row in rows), default=0),
        },
    }
    target = args.out / "a_metrics.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(target, 0o600)
    print(json.dumps(result, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("a-generate", "a-hf-check", "a-report"):
        command = sub.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name in {"a-generate", "a-hf-check"}:
            command.add_argument("--model", required=True)
        if name == "a-generate":
            command.add_argument("--questions", type=Path, required=True)
            command.add_argument("--stage-a-summary", type=Path, required=True)
            command.add_argument("--variant-set", choices=("paraphrase", "original"), required=True)
            command.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.command == "a-generate":
        return a_generation(args)
    if args.command == "a-hf-check":
        return a_hf_check(args)
    return a_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
