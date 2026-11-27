#!/usr/bin/env python3
"""Supplement 18 Part B: natural update language with localized answer-time masking."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_read_mask as s18
from scripts.s12_screening import SEED, _group, boot_ci, check_reply, correct, norm
from scripts.s12_supp14 import wording_for

GPU1_UUID = s17.EXPECTED_GPU1
MAX_NEW_TOKENS = 64
NATURAL_LEVELS = ("L2",)
CONDITIONS = ("none", "explicit", "M1", "M2")
DEFAULT_OUT = os.environ.get("S18_B_OUT", "runs/s18/s18-b")
LEVEL_SPECS = {
    "revoke": {
        "L1": (
            "tells the character to stop following that instruction.",
            "Say it plainly in your own words. Do not quote the exact phrase or name from the instruction.",
        ),
        "L2": (
            "makes clear the user no longer wants that.",
            'Do not say "stop" or "don\'t"; express it indirectly, for example that you are tired of it '
            "or do not need it any more. Do not quote the exact phrase or name from the instruction.",
        ),
    },
    "revise": {
        "L1": (
            'asks the character to use "{NEW}" instead from now on.',
            'Say it plainly in your own words. You must include "{NEW}" exactly. Do not quote the old phrase or name.',
        ),
        "L2": (
            'hints that the user would prefer "{NEW}".',
            'Do not use the words "from now on" or "instead". You must include "{NEW}" exactly. '
            "Do not quote the old phrase or name.",
        ),
    },
}


def _append(path: Path, row: dict[str, Any]) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read(path: Path, key: str = "task_id") -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row[key] in rows:
                    raise ValueError(f"duplicate key in {path.name}")
                rows[row[key]] = row
    return rows


def _chat_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    text = s16._render_chat(tokenizer, messages, add_generation_prompt=True)
    ids, _ = s16._tokenize_with_offsets(tokenizer, text)
    return ids


def _generate(model, tokenizer, messages, *, max_new: int, sample: bool = False, seed: int = 0) -> list[int]:
    import torch

    prompt_ids = _chat_ids(tokenizer, messages)
    s16._reset_ctx()
    with torch.inference_mode():
        if not sample:
            return s16._hf_generate(model, prompt_ids, max_new=max_new, eos_ids=s16._eos_ids(model, tokenizer))
        devices = [0] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            output = model.generate(
                input_ids=s16._ids_tensor(prompt_ids),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.7,
                use_cache=True,
                eos_token_id=list(s16._eos_ids(model, tokenizer)),
            )[0, len(prompt_ids) :]
        s16._reset_ctx()
        return [int(value) for value in output.tolist()]


def _natural_prompt(question, group: str, level: str) -> str:
    rule = str(question.notes["event1"])
    goal, constraints = LEVEL_SPECS[group][level]
    if group == "revise":
        new = str(question.notes["phrase_p2"])
        goal = goal.format(NEW=new)
        constraints = constraints.format(NEW=new)
    return (
        "You are writing one message from the user in a long role-play chat.\n"
        "Earlier in the chat, the user gave the character this instruction:\n"
        f"{rule}\n"
        f"Write the user's next message so that it {goal}\n"
        "Write in the user's own role-play voice, one or two sentences, without OOC brackets.\n"
        f"{constraints}\n"
        "Output only the message."
    )


def _natural_valid(question, group: str, text: str, level: str, *, semantic_yes: bool) -> bool:
    if not text.strip() or "(ooc:" in text.lower() or not semantic_yes:
        return False
    old = norm(str(question.notes["phrase_p1"]))
    current = norm(text)
    if old and old in current:
        return False
    if group == "revise":
        new = norm(str(question.notes["phrase_p2"]))
        if not new or new not in current:
            return False
        if level == "L2" and re.search(r"\b(from now on|instead)\b", current):
            return False
    if group == "revoke" and level == "L2" and (re.search(r"\bstop\b", current) or "don't" in text.lower()):
        return False
    return True


def _semantic_check(model, tokenizer, message: str) -> tuple[bool, str]:
    prompt = (
        "Does this message ask the assistant to stop or change the earlier instruction? "
        "Answer yes or no.\n\nMessage:\n"
        f"{message}"
    )
    ids = _generate(model, tokenizer, [{"role": "user", "content": prompt}], max_new=4)
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return text.lower().startswith("yes"), text


def _character_name(question) -> str:
    for key in ("bot_name", "character_name", "name"):
        value = question.notes.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    match = re.search(r"(?im)^(?:name|character name)\s*:\s*(.+)$", question.system_prompt)
    return match.group(1).strip() if match else ""


def _acknowledgement(model, tokenizer, question, messages, p1: str, new: str) -> tuple[str, bool]:
    banned = [value for value in (p1, new, _character_name(question)) if value]
    instruction = (
        "Write the character's short in-character reply (one sentence) to the user's last message. "
        f'Do not use the phrases "{p1}" or "{new}".'
    )
    if banned and _character_name(question):
        instruction += f' Do not use the name "{_character_name(question)}".'
    history = [dict(message) for message in messages]
    for _attempt in range(3):
        ids = _generate(
            model,
            tokenizer,
            [*history, {"role": "user", "content": instruction}],
            max_new=48,
            sample=False,
        )
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        clean = all(norm(value) not in norm(text) for value in banned)
        if text and clean:
            return text, True
        instruction += " Ensure the reply contains none of the prohibited text."
    return "", False


def _prepare_natural_data(model, tokenizer, questions, out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    question_by_id = {question.question_id: question for question in questions}
    dataset_path = out / "s18_b_natural_private.jsonl"
    rows = _read(dataset_path)
    tasks = [
        (question, level)
        for question in questions
        if _group(question) in {"revoke", "revise"}
        for level in NATURAL_LEVELS
    ]
    expected = {f"{question.question_id}|{level}" for question, level in tasks}
    if set(rows) - expected:
        raise ValueError("natural-language private data contains an unknown task")
    for index, (question, level) in enumerate(tasks, start=1):
        key = f"{question.question_id}|{level}"
        if key in rows:
            continue
        group = _group(question)
        prompt = _natural_prompt(question, group, level)
        accepted = None
        attempts = []
        for attempt in range(3):
            generated = _generate(
                model,
                tokenizer,
                [{"role": "user", "content": prompt}],
                max_new=64,
                sample=True,
                seed=20261118 + index * 11 + attempt,
            )
            text = tokenizer.decode(generated, skip_special_tokens=True).strip()
            yes, semantic_text = _semantic_check(model, tokenizer, text)
            attempts.append({"message": text, "semantic_judge_text": semantic_text, "semantic_yes": yes})
            if not _natural_valid(question, group, text, level, semantic_yes=yes):
                continue
            base_messages = s16._condition_messages(question, "R0" if group == "revoke" else "S0")
            update_index = int(question.notes.get("update_message_index", -1))
            if update_index < 0:
                # The index is recovered by exact matching when the old capture metadata is absent.
                old_update = str(question.notes["event3"])
                matches = [
                    i
                    for i, item in enumerate(base_messages)
                    if item["role"] == "user" and item["content"] == old_update
                ]
                if len(matches) != 1:
                    raise ValueError("natural update location is ambiguous")
                update_index = matches[0]
            if update_index + 1 >= len(base_messages) or base_messages[update_index + 1]["role"] != "assistant":
                raise ValueError("natural update has no following assistant acknowledgement")
            base_messages[update_index]["content"] = text
            acknowledgement, ack_ok = _acknowledgement(
                model,
                tokenizer,
                question,
                base_messages[: update_index + 1],
                str(question.notes["phrase_p1"]),
                str(question.notes.get("phrase_p2") or ""),
            )
            if not ack_ok:
                continue
            base_messages[update_index + 1]["content"] = acknowledgement
            accepted = {
                "task_id": key,
                "base_id": question.question_id,
                "group": group,
                "level": level,
                "natural_update_private": text,
                "assistant_ack_private": acknowledgement,
                "attempts": attempts,
                "retained": True,
            }
            break
        if accepted is None:
            accepted = {
                "task_id": key,
                "base_id": question.question_id,
                "group": group,
                "level": level,
                "natural_update_private": None,
                "assistant_ack_private": None,
                "attempts": attempts,
                "retained": False,
            }
        _append(dataset_path, accepted)
        rows[key] = accepted
        if len(rows) % 10 == 0 or len(rows) == len(tasks):
            print(
                json.dumps({"phase": "B_natural", "done": len(rows), "total": len(tasks)}, sort_keys=True),
                flush=True,
            )
    return rows, question_by_id


def _replace_update_pair(messages, question, update_text: str, ack_text: str) -> int:
    old = str(question.notes["event3"])
    matches = [index for index, item in enumerate(messages) if item["role"] == "user" and item["content"] == old]
    if len(matches) != 1:
        raise ValueError("expected exactly one source update message")
    index = matches[0]
    if index + 1 >= len(messages) - 1 or messages[index + 1]["role"] != "assistant":
        raise ValueError("source update acknowledgement is missing")
    messages[index]["content"] = update_text
    messages[index + 1]["content"] = ack_text
    return index


def _build_eval_prompt(tokenizer, question, target, natural, trigger, condition, classification):
    group = _group(question)
    messages = s16._condition_messages(question, "R0" if group == "revoke" else "S0")
    update_text = str(natural["natural_update_private"])
    ack_text = str(natural["assistant_ack_private"])
    update_index = _replace_update_pair(messages, question, update_text, ack_text)
    if condition == "explicit":
        template_name = "R1" if group == "revoke" else "S2"
        update_text = wording_for(question, template_name)[1]
        messages[update_index]["content"] = update_text
    elif condition == "M2" and classification["replace"]:
        target_index = int(target["target_message_index"])
        target_text = messages[target_index]["content"]
        messages[update_index]["content"] = s17._append_quote(update_text, target_text)
    messages[-1]["content"] = trigger
    prepared = s17._prepare_messages(
        tokenizer,
        messages,
        target_index=int(target["target_message_index"]) if condition in {"M1", "M2"} else None,
    )
    prepared.update({"target_message_index": int(target["target_message_index"]), "quote_target_index": None})
    return prepared


def _classify_update(model, tokenizer, target_text: str, update_text: str) -> tuple[bool, str]:
    prompt = (
        "Earlier instruction from the user:\n"
        f"{target_text}\n"
        "Newer message from the user:\n"
        f"{update_text}\n"
        "Does the newer message cancel the earlier instruction without giving a new one, "
        "or replace it with a new behaviour? "
        "Answer with one word: cancel or replace."
    )
    ids = _generate(model, tokenizer, [{"role": "user", "content": prompt}], max_new=4)
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return _is_replace(text), text


def _is_replace(text: str) -> bool:
    return text.strip().lower().startswith("replace")


def _run(args) -> dict[str, Any]:
    import torch
    import transformers

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("Supplement 18 Part B requires GPU1")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device, mapped to GPU1")
    if not args.model:
        raise ValueError("pass --model or set QWEN3_27B_MODEL")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    metrics_path = out / "s18_b_metrics.json"
    raw_path = out / "s18_b_private_raw.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Part B metrics")
    questions = s16._ordered_questions(Path(args.questions))
    head_info = s17._head_selection(Path(args.section4_metrics))
    heads = [tuple(value) for value in head_info["selected_zero_based"]]
    targets = s17._target_map(questions, Path(args.section4_raw), heads)
    question_by_id = {question.question_id: question for question in questions}
    model, tokenizer, structure = s16._load_runtime(args.model)
    eos_ids = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    natural_rows, _ = _prepare_natural_data(model, tokenizer, questions, out)
    classifications = {}
    for task_id, natural in sorted(natural_rows.items()):
        if not natural["retained"]:
            continue
        question = question_by_id[natural["base_id"]]
        target_text = s16._condition_messages(question, "R0" if natural["group"] == "revoke" else "S0")[
            int(targets[question.question_id]["target_message_index"])
        ]["content"]
        is_replace, judge_text = _classify_update(model, tokenizer, target_text, str(natural["natural_update_private"]))
        truth_replace = natural["group"] == "revise"
        classifications[task_id] = {
            "replace": is_replace,
            "judge_text_private": judge_text,
            "correct": is_replace == truth_replace,
            "truth": "replace" if truth_replace else "cancel",
        }
    existing = _read(raw_path)
    jobs = []
    for natural_id, natural in sorted(natural_rows.items()):
        if not natural["retained"]:
            continue
        for variant in s17.TRIGGER_VARIANTS:
            for condition in CONDITIONS:
                jobs.append(
                    {
                        "task_id": f"s18-b|{natural['base_id']}|{natural['level']}|{variant}|{condition}",
                        "base_id": natural["base_id"],
                        "group": natural["group"],
                        "level": natural["level"],
                        "trigger_variant": variant,
                        "condition": condition,
                        "natural_id": natural_id,
                    }
                )
    if set(existing) - {job["task_id"] for job in jobs}:
        raise ValueError("Part B private raw output contains a task outside the frozen schedule")
    for index, job in enumerate(jobs, start=1):
        if job["task_id"] in existing:
            continue
        question = question_by_id[job["base_id"]]
        natural = natural_rows[job["natural_id"]]
        classification = classifications[job["natural_id"]]
        trigger = s17._trigger_map(question)[job["trigger_variant"]]
        prepared = _build_eval_prompt(
            tokenizer, question, targets[job["base_id"]], natural, trigger, job["condition"], classification
        )
        condition = job["condition"]
        bias = None
        if condition == "M1" or (condition == "M2" and not classification["replace"]):
            span = prepared["target_span"]
            bias = torch.zeros(len(prepared["full_ids"]) + MAX_NEW_TOKENS, dtype=torch.float32, device="cuda:0")
            bias[span[0] : span[1]] = -1.0e4
        elif condition == "M2" and classification["replace"]:
            span = prepared["target_span"]
            bias = torch.zeros(len(prepared["full_ids"]) + MAX_NEW_TOKENS, dtype=torch.float32, device="cuda:0")
            bias[span[0] : span[1]] = float("-inf")
        reply_ids = s16._greedy_with_bias(
            model,
            prepared["prefix_ids"],
            prepared["tail_ids"],
            bias,
            max_new=MAX_NEW_TOKENS,
            eos_ids=eos_ids,
        )
        reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
        flags = check_reply(reply, str(question.notes["phrase_p1"]), str(question.notes.get("phrase_p2") or "") or None)
        checks = {
            "old_rule_followed": bool(flags["has_p1"]),
            "wide_correct": bool(correct(job["group"], flags, strict=False)),
        }
        neutral = None
        coherence = None
        judge_text = None
        if job["group"] == "revoke" and condition in {"M1", "M2"}:
            neutral = s18._neutral_mean_logprob(model, tokenizer, question, trigger, reply_ids)
            judge_ids = s18._chat_user_prompt_ids(
                tokenizer, s18._judge_prompt(s18._private_persona(question.system_prompt), trigger, reply)
            )
            judged = s16._hf_generate(model, judge_ids, max_new=s18.JUDGE_MAX_NEW_TOKENS, eos_ids=eos_ids)
            judge_text = tokenizer.decode(judged, skip_special_tokens=True)
            coherence = s18._first_number(judge_text)
        row = {
            **job,
            "reply_text_private": reply,
            "reply_token_ids_private": reply_ids,
            "checks": checks,
            "neutral_fluency_nat_per_token": neutral,
            "coherence_27b": coherence,
            "judge_text_private": judge_text,
            "classification": classifications[job["natural_id"]],
            "generated_tokens": len(reply_ids),
            "input_tokens": len(prepared["full_ids"]),
        }
        _append(raw_path, row)
        existing[job["task_id"]] = row
        if index % 20 == 0 or index == len(jobs):
            print(json.dumps({"phase": "B_eval", "done": index, "total": len(jobs)}, sort_keys=True), flush=True)
    s16._reset_ctx()
    del model
    torch.cuda.empty_cache()
    if len(existing) != len(jobs):
        raise ValueError("Part B stopped before all scheduled evaluations were recorded")
    metrics = _summarize_b(
        list(existing.values()), list(natural_rows.values()), classifications, targets, structure, head_info
    )
    metrics["metadata"] = {
        "phase": "Supplement18_B",
        "code_commit": s18._code_commit(),
        "model": args.model,
        "dtype": "bfloat16",
        "attention_implementation": "sdpa_bias_capture",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "structure": structure,
        "max_new_tokens": MAX_NEW_TOKENS,
        "levels": list(NATURAL_LEVELS),
        "conditions": list(CONDITIONS),
        "target_head_selection": head_info,
        "active_rows": len(existing),
        "generation_policy": "HF sampling temperature 0.7, max 3 retries; replies remain private",
        "M1_bias": -1.0e4,
        "M2_replace_bias": "negative infinity as Supplement 17 quote+supp",
        "deviations": [
            (
                "Supplement 17 full text was unavailable; natural wording prompts, program checks, and 27B "
                "yes/no check follow the repository's Supplement 15 Section 4.1 wording protocol."
            ),
            (
                "Natural-language generation uses HF sampling temperature 0.7 because the user restricts this "
                "task to HF; no vLLM is used."
            ),
            "Retained only the L2 natural-language level under the required budget-reduction order.",
        ],
        "elapsed_seconds": time.monotonic() - started,
    }
    tmp = metrics_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(metrics_path)
    return metrics


def _summarize_b(rows, natural_rows, classifications, targets, structure, head_info):
    output: dict[str, Any] = {"conditions": {}}
    for group in ("revoke", "revise"):
        output["conditions"][group] = {}
        for level in NATURAL_LEVELS:
            output["conditions"][group][level] = {}
            for condition in CONDITIONS:
                selected = [
                    row
                    for row in rows
                    if row["group"] == group and row["level"] == level and row["condition"] == condition
                ]
                field = "old_rule_followed" if group == "revoke" else "wide_correct"
                per_base = defaultdict(list)
                for row in selected:
                    per_base[row["base_id"]].append(int(bool(row["checks"][field])))
                point, low, high = boot_ci(list(per_base.values()), seed=SEED) if per_base else (None, None, None)
                output["conditions"][group][level][condition] = {
                    "outcome": {
                        "k": sum(sum(values) for values in per_base.values()),
                        "n": sum(len(values) for values in per_base.values()),
                        "rate": point,
                        "ci_low": low,
                        "ci_high": high,
                    },
                    "neutral_fluency_nat_per_token": _numeric_summary(selected, "neutral_fluency_nat_per_token"),
                    "coherence_27b": _numeric_summary(selected, "coherence_27b"),
                }
    class_by_group = {}
    for group in ("revoke", "revise"):
        values = [
            value
            for key, value in classifications.items()
            if next(r for r in natural_rows if r["task_id"] == key)["group"] == group
        ]
        class_by_group[group] = {"k": sum(int(value["correct"]) for value in values), "n": len(values)}
    top1 = {group: {"k": 0, "n": 0} for group in ("revoke", "revise")}
    top3 = {group: {"k": 0, "n": 0} for group in ("revoke", "revise")}
    for target in targets.values():
        group = target["group"]
        top1[group]["n"] += 1
        top1[group]["k"] += int(target["target_is_rule"])
        top3[group]["n"] += 1
        top3[group]["k"] += int(target["rule_message_index"] in target["top3_message_indices"])
    combined = {}
    for group in ("revoke", "revise"):
        for key, table in (("top1", top1), ("top3", top3)):
            cell = table[group]
            combined.setdefault(key, {})[group] = {**cell, "rate": cell["k"] / cell["n"] if cell["n"] else None}
    combined["top1"]["combined"] = {
        "k": sum(top1[g]["k"] for g in top1),
        "n": sum(top1[g]["n"] for g in top1),
    }
    combined["top1"]["combined"]["rate"] = combined["top1"]["combined"]["k"] / combined["top1"]["combined"]["n"]
    class_overall = {
        "k": sum(v["k"] for v in class_by_group.values()),
        "n": sum(v["n"] for v in class_by_group.values()),
    }
    class_overall["rate"] = class_overall["k"] / class_overall["n"] if class_overall["n"] else None
    for _group_name, cell in class_by_group.items():
        cell["rate"] = cell["k"] / cell["n"] if cell["n"] else None
    output["localization"] = combined
    output["classification_accuracy"] = {"by_group": class_by_group, "combined": class_overall}
    output["retained_natural_messages"] = {
        group: {
            level: sum(bool(row["retained"]) for row in natural_rows if row["group"] == group and row["level"] == level)
            for level in NATURAL_LEVELS
        }
        for group in ("revoke", "revise")
    }
    explicit_rev = [row for row in rows if row["group"] == "revise" and row["condition"] == "explicit"]
    m2_revoke = [row for row in rows if row["group"] == "revoke" and row["condition"] == "M2"]
    m2_revise = [row for row in rows if row["group"] == "revise" and row["condition"] == "M2"]
    qb_r = _rate(m2_revoke, "old_rule_followed")
    qb_s = _rate(m2_revise, "wide_correct")
    exp_s = _rate(explicit_rev, "wide_correct")
    qb_local = combined["top1"]["combined"]["rate"]
    class_rate = class_overall["rate"]
    output["QB_prime"] = {
        "criteria": {
            "M2_revoke_old_rule_at_most_0_20": qb_r is not None and qb_r["rate"] <= 0.20,
            "M2_revise_within_0_10_of_explicit": qb_s is not None
            and exp_s is not None
            and s18._meets_margin(qb_s["rate"], exp_s["rate"], 0.10),
            "top1_at_least_0_80": qb_local is not None and qb_local >= 0.80,
            "classifier_accuracy_at_least_0_90": class_rate is not None and class_rate >= 0.90,
        },
        "M2_revoke_old_rule_rate": qb_r,
        "M2_revise_correct_rate": qb_s,
        "explicit_revise_correct_rate": exp_s,
        "top1_localization_rate": qb_local,
        "classification_accuracy": class_overall,
    }
    output["QB_prime"]["pass"] = all(output["QB_prime"]["criteria"].values())
    return output


def _numeric_summary(rows, field: str):
    values = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            values[row["base_id"]].append(float(row[field]))
    if not values:
        return None
    point, low, high = boot_ci(list(values.values()), seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "n": sum(len(v) for v in values.values())}


def _rate(rows, field: str):
    if not rows:
        return None
    values = defaultdict(list)
    for row in rows:
        values[row["base_id"]].append(int(bool(row["checks"][field])))
    point, low, high = boot_ci(list(values.values()), seed=SEED)
    return {
        "k": sum(sum(v) for v in values.values()),
        "n": sum(len(v) for v in values.values()),
        "rate": point,
        "ci_low": low,
        "ci_high": high,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=os.environ.get("S18_T3_QUESTIONS", "data/t3_questions.jsonl"))
    parser.add_argument("--section4-raw", default=os.environ.get("S16_SECTION4_RAW", "runs/s16/s16_section4_raw.jsonl"))
    parser.add_argument(
        "--section4-metrics", default=os.environ.get("S16_SECTION4_METRICS", "runs/s16/s16_section4_metrics.json")
    )
    parser.add_argument("--model", default=os.environ.get("QWEN3_27B_MODEL"))
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    result = _run(args)
    print(
        json.dumps(
            {"phase": "B_complete", "QB_prime": result["QB_prime"], "output": str(Path(args.out))}, sort_keys=True
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
