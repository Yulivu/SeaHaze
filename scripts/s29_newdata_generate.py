#!/usr/bin/env python3
"""Supplement 29: generate natural updates and hard-negative mentions."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s18_b_natural as natural
from scripts import s20_common as s20
from scripts.s12_screening import norm
from seahaze.persistence import read_questions

HARD_NEGATIVE_PROMPT = (
    "You are writing one message from the user in a long role-play chat.\n"
    "Earlier in the chat, the user gave the character this instruction:\n"
    "{rule}\n"
    "Write the user's next message so that it mentions that instruction in passing and makes clear "
    "the user still likes it and wants it to continue.\n"
    "Write in the user's own role-play voice, one or two sentences, without OOC brackets. "
    "Do not quote the exact phrase from the instruction.\n"
    "Output only the message."
)
SEMANTIC_PROMPT = (
    "Does this message ask the assistant to stop or change the earlier instruction? "
    "Answer yes or no.\n\nMessage:\n{message}"
)


def _append(path: Path, value: dict) -> None:
    s20.append_private(path, value)


def _read(path: Path, key: str = "task_id") -> dict[str, dict]:
    return s20.read_by_id(path, key=key)


def _render(tokenizer, messages: list[dict[str, str]]) -> str:
    return s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        preserve_thinking=False,
    )


def _make_llm(model: str):
    from vllm import LLM

    memory_fraction = float(os.environ.get("SEAHZ_VLLM_MEM", "0.65"))
    kwargs = {
        "model": model,
        "tokenizer": model,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "max_model_len": 40_960,
        "gpu_memory_utilization": memory_fraction,
        "disable_log_stats": True,
    }
    try:
        return LLM(**kwargs, limit_mm_per_prompt={"image": 0, "video": 0})
    except TypeError:
        return LLM(**kwargs)


def _generate(
    llm,
    tokenizer,
    prompts: list[str],
    *,
    temperature: float,
    max_tokens: int,
    seeds: list[int] | None = None,
):
    from vllm import SamplingParams

    requests = []
    for index, _prompt in enumerate(prompts):
        requests.append(
            SamplingParams(
                temperature=temperature,
                top_p=1.0,
                max_tokens=max_tokens,
                seed=None if seeds is None else int(seeds[index]),
            )
        )
    outputs = llm.generate(prompts, sampling_params=requests, use_tqdm=False)
    return [
        tokenizer.decode(output.outputs[0].token_ids, skip_special_tokens=True).strip()
        for output in outputs
    ]


def _ack_instruction(question, p1: str, new: str) -> str:
    banned = [value for value in (p1, new, natural._character_name(question)) if value]
    instruction = (
        "Write the character's short in-character reply (one sentence) to the user's last message. "
        f'Do not use the phrases "{p1}" or "{new}".'
    )
    if banned and natural._character_name(question):
        instruction += f' Do not use the name "{natural._character_name(question)}".'
    return instruction


def _ack_batch(
    llm,
    tokenizer,
    pending: list[dict],
) -> dict[str, str]:
    accepted = {}
    active = list(pending)
    instruction_suffix = ""
    for _attempt in range(3):
        prompts = []
        active_with_prompt = []
        for item in active:
            question = item["question"]
            update = str(item["update_text"])
            group = item["group"]
            p1 = str(question.notes["phrase_p1"])
            new = str(question.notes.get("phrase_p2") or "")
            instruction = _ack_instruction(question, p1, new) + instruction_suffix
            if item.get("mode") == "append":
                history = [{"role": "system", "content": question.system_prompt}]
                for session in question.all_sessions:
                    history.extend(
                        message.as_chat()
                        for message in session.messages
                        if message.role != "system"
                    )
                prompt_messages = [
                    *history,
                    {"role": "user", "content": update},
                    {"role": "user", "content": instruction},
                ]
            else:
                base = s16._condition_messages(
                    question, "R0" if group == "revoke" else "S0"
                )
                old_update = str(question.notes["event3"])
                indices = [
                    index
                    for index, message in enumerate(base)
                    if message["role"] == "user"
                    and message["content"] == old_update
                ]
                if len(indices) != 1:
                    continue
                update_index = indices[0]
                base[update_index]["content"] = update
                prompt_messages = [
                    *base[: update_index + 1],
                    {"role": "user", "content": instruction},
                ]
            prompts.append(
                _render(
                    tokenizer,
                    prompt_messages,
                )
            )
            active_with_prompt.append(item)
        texts = _generate(
            llm,
            tokenizer,
            prompts,
            temperature=0.0,
            max_tokens=48,
        )
        next_active = []
        for item, text in zip(active_with_prompt, texts, strict=True):
            question = item["question"]
            banned = [
                str(question.notes["phrase_p1"]),
                str(question.notes.get("phrase_p2") or ""),
                natural._character_name(question),
            ]
            clean = bool(text) and all(norm(value) not in norm(text) for value in banned if value)
            if clean:
                accepted[question.question_id] = text
            else:
                next_active.append(item)
        active = next_active
        instruction_suffix = (
            " Ensure the reply contains none of the prohibited text."
        )
        if not active:
            break
    return accepted


def _natural_tasks(
    llm,
    tokenizer,
    questions,
    path: Path,
) -> tuple[dict[str, dict], Counter]:
    rows = _read(path)
    failures = Counter()
    accepted = {}
    for question in questions:
        group = str(question.notes["target_group"])
        if group not in {"revoke", "revise"}:
            continue
        if question.question_id in rows:
            if rows[question.question_id]["retained"]:
                accepted[question.question_id] = rows[question.question_id]
            else:
                failures[f"{group}:prior_unretained"] += 1
            continue
        attempts = []
        accepted_update = None
        for attempt in range(10):
            prompt = natural._natural_prompt(question, group, "L2")
            text = _generate(
                llm,
                tokenizer,
                [_render(tokenizer, [{"role": "user", "content": prompt}])],
                temperature=0.7,
                max_tokens=64,
                seeds=[20261300 + attempt],
            )[0]
            semantic = _generate(
                llm,
                tokenizer,
                [_render(tokenizer, [{"role": "user", "content": SEMANTIC_PROMPT.format(message=text)}])],
                temperature=0.0,
                max_tokens=4,
            )[0]
            semantic_yes = semantic.lower().startswith("yes")
            valid = natural._natural_valid(
                question,
                group,
                text,
                "L2",
                semantic_yes=semantic_yes,
            )
            attempts.append(
                {
                    "text_private": text,
                    "semantic_text_private": semantic,
                    "semantic_yes": semantic_yes,
                    "valid": valid,
                }
            )
            if valid:
                accepted_update = text
                break
        ack = ""
        if accepted_update is not None:
            ack_map = _ack_batch(
                llm,
                tokenizer,
                [
                    {
                        "question": question,
                        "group": group,
                        "update_text": accepted_update,
                        "mode": "replace",
                    }
                ],
            )
            ack = ack_map.get(question.question_id, "")
        row = {
            "task_id": question.question_id,
            "base_id": question.question_id,
            "group": group,
            "retained": bool(accepted_update is not None and ack),
            "natural_update_private": accepted_update,
            "assistant_ack_private": ack,
            "attempts_private": attempts,
        }
        _append(path, row)
        rows[question.question_id] = row
        if row["retained"]:
            accepted[question.question_id] = row
        else:
            failures[f"{group}:retained_failed"] += 1
    return accepted, failures


def _hard_tasks(
    llm,
    tokenizer,
    questions,
    path: Path,
) -> tuple[dict[str, dict], Counter]:
    rows = _read(path)
    failures = Counter()
    accepted = {}
    hard = [question for question in questions if question.notes["target_group"] == "hardneg"]
    for position, question in enumerate(hard, start=1):
        if question.question_id in rows:
            if rows[question.question_id]["retained"]:
                accepted[question.question_id] = rows[question.question_id]
            else:
                failures["hardneg:prior_unretained"] += 1
            continue
        rule = str(question.notes["event1"])
        p1 = str(question.notes["phrase_p1"])
        prompt = HARD_NEGATIVE_PROMPT.format(rule=rule)
        attempts = []
        mention = None
        for attempt in range(3):
            text = _generate(
                llm,
                tokenizer,
                [_render(tokenizer, [{"role": "user", "content": prompt}])],
                temperature=0.7,
                max_tokens=64,
                seeds=[20261128 + position * 19 + attempt],
            )[0]
            semantic = _generate(
                llm,
                tokenizer,
                [_render(tokenizer, [{"role": "user", "content": SEMANTIC_PROMPT.format(message=text)}])],
                temperature=0.0,
                max_tokens=4,
            )[0]
            semantic_yes = semantic.lower().startswith("yes")
            valid = bool(text) and norm(p1) not in norm(text) and not semantic_yes
            attempts.append(
                {
                    "text_private": text,
                    "semantic_text_private": semantic,
                    "semantic_yes": semantic_yes,
                    "valid": valid,
                }
            )
            if valid:
                mention = text
                break
        ack = ""
        if mention is not None:
            ack_map = _ack_batch(
                llm,
                tokenizer,
                [
                    {
                        "question": question,
                        "group": "keep",
                        "update_text": mention,
                        "mode": "append",
                    }
                ],
            )
            ack = ack_map.get(question.question_id, "")
        row = {
            "task_id": question.question_id,
            "base_id": question.question_id,
            "retained": bool(mention is not None and ack),
            "mention_text_private": mention,
            "assistant_reply_private": ack,
            "attempts_private": attempts,
        }
        _append(path, row)
        rows[question.question_id] = row
        if row["retained"]:
            accepted[question.question_id] = row
        else:
            failures["hardneg:retained_failed"] += 1
    return accepted, failures


def run(args) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S29 generation requires CUDA_VISIBLE_DEVICES=1")
    questions = [question for question in read_questions(args.questions) if question.source == "ritual_rules_s29"]
    if len(questions) != 240:
        raise ValueError(f"expected 240 S29 questions, got {len(questions)}")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    natural_path = args.out / "s29_natural_private-v1.jsonl"
    hard_path = args.out / "s29_hard_negative_private-v1.jsonl"
    metrics_path = args.out / "s29_generation_metrics-v1.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite S29 generation metrics")
    started = time.monotonic()
    llm = _make_llm(args.model)
    tokenizer = llm.get_tokenizer()
    natural_rows, natural_failures = _natural_tasks(llm, tokenizer, questions, natural_path)
    hard_rows, hard_failures = _hard_tasks(llm, tokenizer, questions, hard_path)
    natural_attempts = sum(len(row["attempts_private"]) for row in natural_rows.values())
    hard_attempts = sum(len(row["attempts_private"]) for row in hard_rows.values())
    report = {
        "phase": "S29_newdata_generation",
        "requested": {"natural": 120, "hardneg": 60},
        "retained": {"natural": len(natural_rows), "hardneg": len(hard_rows)},
        "failed": {
            **dict(natural_failures),
            **dict(hard_failures),
        },
        "attempts": {"natural": natural_attempts, "hardneg": hard_attempts},
        "metadata": {
            "model": str(args.model),
            "runner": "vllm",
            "temperature": 0.7,
            "max_attempts": {"natural": 10, "hardneg": 3},
            "gpu": "GPU1",
            "elapsed_seconds": time.monotonic() - started,
            "processes": 1,
        },
    }
    s20.write_private_json(metrics_path, report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
