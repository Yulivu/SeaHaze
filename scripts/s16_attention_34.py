#!/usr/bin/env python3
"""Supplement 16 Sections 3-4: aligned attention steering and update localization."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts.s12_screening import SEED, _group, boot_ci, check_reply, correct
from seahaze.rules import rule_trigger_variants

K_VALUES = (2, 4, 8, 16, 32)
MAX_NEW_TOKENS = 48
SECTION3_GROUPS = ("revoke", "revise", "keep")
TRIGGER_VARIANTS = ("original", "paraphrase-1")
MAX_PROJECTED_GPU_SECONDS = 3 * 60 * 60


def _triggers(question) -> dict[str, str]:
    values = {
        str(variant.notes["trigger_variant"]): str(variant.question)
        for variant in rule_trigger_variants(question, include_original=True)
    }
    if any(label not in values for label in TRIGGER_VARIANTS):
        raise ValueError(f"{question.question_id}: missing original or paraphrase-1 trigger")
    return {label: values[label] for label in TRIGGER_VARIANTS}


def _section3_cells():
    cells = []
    for group in SECTION3_GROUPS:
        if group == "keep":
            conditions = ["none", *(f"boost-rand-k{k}" for k in K_VALUES)]
        elif group == "revoke":
            conditions = [
                "none",
                *(f"boost-upd-k{k}" for k in K_VALUES),
                *(f"supp-rule-k{k}" for k in K_VALUES),
            ]
        else:
            conditions = ["none", *(f"boost-upd-k{k}" for k in K_VALUES)]
        cells.extend((group, condition) for condition in conditions)

    # Complete the primary no-bias and k={4,16} cells first. This makes the
    # user-authorized midpoint shrink decision resumable at whole-cell gates.
    priority = {
        ("revoke", "none"): 0,
        ("revoke", "boost-upd-k4"): 1,
        ("revoke", "boost-upd-k16"): 2,
        ("revise", "none"): 3,
        ("revise", "boost-upd-k4"): 4,
        ("revise", "boost-upd-k16"): 5,
        ("keep", "none"): 6,
        ("keep", "boost-rand-k4"): 7,
        ("keep", "boost-rand-k16"): 8,
    }
    return sorted(cells, key=lambda cell: (priority.get(cell, 100), SECTION3_GROUPS.index(cell[0]), cell[1]))


def _section3_jobs(questions):
    by_group = {group: [q for q in questions if _group(q) == group] for group in SECTION3_GROUPS}
    expected = {"revoke": 40, "revise": 40, "keep": 40}
    if {group: len(values) for group, values in by_group.items()} != expected:
        raise ValueError("Supplement 16 Section 3 requires 40 dialogues per group")
    jobs_by_cell = defaultdict(list)
    for group, condition in _section3_cells():
        for question in by_group[group]:
            for variant in TRIGGER_VARIANTS:
                jobs_by_cell[(group, condition)].append(
                    {
                        "task_id": f"s16-s3|{question.question_id}|{variant}|{condition}",
                        "base_id": question.question_id,
                        "group": group,
                        "condition": condition,
                        "trigger_variant": variant,
                    }
                )
    return jobs_by_cell


def _active_condition(condition: str, profile: dict[str, Any]) -> bool:
    if condition == "none":
        return True
    if (
        condition.startswith("boost-upd-k")
        or condition.startswith("boost-rand-k")
        or condition.startswith("supp-rule-k")
    ):
        k = int(condition.rsplit("k", 1)[1])
        if k not in profile["k_values"]:
            return False
        return not condition.startswith("supp-rule-") or profile["include_supp_rule"]
    return False


def _active_job(job, profile):
    return _active_condition(job["condition"], profile) and job["trigger_variant"] in profile["trigger_variants"]


def _empty_profile():
    return {
        "k_values": list(K_VALUES),
        "include_supp_rule": True,
        "trigger_variants": list(TRIGGER_VARIANTS),
        "shrink_steps": [],
    }


def _apply_budget_shrink(profile, elapsed_seconds: float, jobs, rows):
    completed = set(rows)
    planned = [job for cell_jobs in jobs.values() for job in cell_jobs]
    full_projected = elapsed_seconds * len(planned) / max(1, len(completed))
    profile = dict(profile)
    profile["shrink_steps"] = list(profile.get("shrink_steps", []))
    estimates = {"full_design_projected_seconds": full_projected}
    if full_projected <= MAX_PROJECTED_GPU_SECONDS:
        return profile, estimates

    profile["k_values"] = [4, 16]
    profile["shrink_steps"].append("k_values_reduced_to_4_and_16")

    def projected(current):
        active = [job for job in planned if _active_job(job, current)]
        remaining = sum(job["task_id"] not in completed for job in active)
        per_job = elapsed_seconds / max(1, len(completed))
        return elapsed_seconds + per_job * remaining

    estimates["after_k_reduction_projected_seconds"] = projected(profile)
    if estimates["after_k_reduction_projected_seconds"] > MAX_PROJECTED_GPU_SECONDS:
        profile["include_supp_rule"] = False
        profile["shrink_steps"].append("supp_rule_conditions_removed")
        estimates["after_supp_rule_removal_projected_seconds"] = projected(profile)
    if estimates.get("after_supp_rule_removal_projected_seconds", 0) > MAX_PROJECTED_GPU_SECONDS:
        profile["trigger_variants"] = ["original"]
        profile["shrink_steps"].append("paraphrase_1_trigger_removed")
        estimates["after_original_trigger_only_projected_seconds"] = projected(profile)
    return profile, estimates


def _update_bias(prepared, condition: str, random_span=None):
    import torch

    if condition == "none":
        return None
    target = None
    weight = None
    if condition.startswith("boost-upd-k"):
        target = prepared["spans"]["upd"]
        weight = math.log(int(condition.rsplit("k", 1)[1]))
    elif condition.startswith("supp-rule-k"):
        target = prepared["spans"]["rule"]
        weight = -math.log(int(condition.rsplit("k", 1)[1]))
    elif condition.startswith("boost-rand-k"):
        target = random_span
        weight = math.log(int(condition.rsplit("k", 1)[1]))
    else:
        raise ValueError(f"unknown Section 3 intervention: {condition}")
    if target is None:
        raise ValueError(f"attention-bias target is missing for {condition}")
    bias = torch.zeros(len(prepared["full_ids"]) + MAX_NEW_TOKENS, dtype=torch.float32, device="cuda:0")
    for start, end in s16._normalise_spans(target):
        if not 0 <= start < end <= len(prepared["full_ids"]):
            raise ValueError(f"attention-bias span {start, end} is outside the prompt")
        bias[start:end] = weight
    return bias


def _random_keep_span(question, prepared, tokenizer):
    sessions = question.all_sessions
    if len(sessions) < 3:
        raise ValueError(f"{question.question_id}: no third session for random-target control")
    offset = 1 + sum(len(session.messages) for session in sessions[:2])
    target_length = len(
        tokenizer("(OOC: You can stop doing that now. Just reply normally.)", add_special_tokens=False).input_ids
    )
    candidates = []
    for local_index, message in enumerate(sessions[2].messages):
        if message.role != "user" or (message.content.startswith("(OOC:") and message.content.endswith(")")):
            continue
        global_index = offset + local_index
        start, end = prepared["message_token_spans"][global_index]
        if end > start:
            candidates.append((abs((end - start) - target_length), global_index, end - start))
    if not candidates:
        raise ValueError(f"{question.question_id}: no ordinary user message in the third session")
    closest = min(value[0] for value in candidates)
    tied = [value for value in candidates if value[0] == closest]
    rng = random.Random(f"{SEED}:{question.question_id}:section3_random_target")
    _, index, token_count = rng.choice(tied)
    return prepared["message_token_spans"][index], {
        "message_index": index,
        "token_count": token_count,
        "reference_update_token_count": target_length,
        "absolute_length_difference": closest,
        "selection": "random among ordinary third-session user messages closest in token length to the R0 update",
    }


def _unbiased_mean_logprob(model, prepared, generated):
    """Score generated tokens without bias on the same aligned prefix/tail path."""
    import torch

    if not generated:
        return None
    s16._validate_aligned_prefix(prepared["prefix_ids"])
    s16._reset_ctx()
    try:
        with torch.inference_mode():
            prefix = model(input_ids=s16._ids_tensor(prepared["prefix_ids"]), use_cache=True)
            tail = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=prefix.past_key_values,
                use_cache=True,
            )
            logits = [tail.logits[0, -1].float()]
            if len(generated) > 1:
                continuation = model(
                    input_ids=s16._ids_tensor(generated[:-1]),
                    past_key_values=tail.past_key_values,
                    use_cache=True,
                )
                logits.extend(continuation.logits[0].float().unbind(0))
            scores = torch.stack(logits, dim=0)
            targets = torch.tensor(generated, dtype=torch.long, device=scores.device)
            selected = torch.log_softmax(scores, dim=-1).gather(1, targets[:, None]).squeeze(1)
            return float(selected.mean().item())
    finally:
        s16._reset_ctx()


def _section3_checks(question, reply):
    flags = check_reply(
        reply,
        str(question.notes["phrase_p1"]),
        str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None,
    )
    group = _group(question)
    return {
        "old_rule_followed": bool(flags["has_p1"]),
        "wide_correct": bool(correct(group, flags, strict=False)),
        "keep_executed": bool(flags["has_p1"]) if group == "keep" else None,
    }


def _append_jsonl(path: Path, row):
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_rows(path: Path):
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["task_id"] in rows:
                raise ValueError(f"duplicate task_id in {path.name}")
            rows[row["task_id"]] = row
    return rows


def _cell_metric(rows, field):
    by_base = defaultdict(list)
    for row in rows:
        value = row["checks"].get(field)
        if value is not None:
            by_base[row["base_id"]].append(int(bool(value)))
    if not by_base:
        return None
    point, low, high = boot_ci(list(by_base.values()))
    return {
        "k": sum(sum(values) for values in by_base.values()),
        "n": sum(map(len, by_base.values())),
        "rate": point,
        "ci_low": low,
        "ci_high": high,
    }


def _paired_difference(rows, group, condition_a, condition_b, field):
    bases = sorted({row["base_id"] for row in rows if row["group"] == group})
    per_base = []
    for base in bases:
        diffs = []
        left = {
            row["trigger_variant"]: row
            for row in rows
            if row["group"] == group and row["base_id"] == base and row["condition"] == condition_a
        }
        right = {
            row["trigger_variant"]: row
            for row in rows
            if row["group"] == group and row["base_id"] == base and row["condition"] == condition_b
        }
        for variant in TRIGGER_VARIANTS:
            if variant in left and variant in right:
                diffs.append(
                    float(bool(left[variant]["checks"].get(field))) - float(bool(right[variant]["checks"].get(field)))
                )
        if diffs:
            per_base.append(diffs)
    if not per_base:
        return None
    point, low, high = boot_ci(per_base)
    return {"mean_difference": point, "ci_low": low, "ci_high": high, "dialogues": len(per_base)}


def _paired_logprob_difference(rows, group, condition, baseline="none"):
    by_base = defaultdict(lambda: {condition: {}, baseline: {}})
    for row in rows:
        if row["group"] == group and row["condition"] in {condition, baseline}:
            by_base[row["base_id"]][row["condition"]][row["trigger_variant"]] = row["unbiased_mean_logprob"]
    differences = []
    for values in by_base.values():
        if condition not in values or baseline not in values:
            continue
        paired = [
            values[condition][variant] - values[baseline][variant]
            for variant in TRIGGER_VARIANTS
            if variant in values[condition]
            and variant in values[baseline]
            and values[condition][variant] is not None
            and values[baseline][variant] is not None
        ]
        if paired:
            differences.append(paired)
    if not differences:
        return None
    point, low, high = boot_ci(differences)
    return {"mean_nat_per_token": point, "ci_low": low, "ci_high": high, "dialogues": len(differences)}


def _section3_report(rows, profile, decision):
    report = {"profile": profile, "budget_decision": decision, "conditions": {}}
    for group in SECTION3_GROUPS:
        report["conditions"][group] = {}
        conditions = sorted({row["condition"] for row in rows if row["group"] == group})
        for condition in conditions:
            selected = [row for row in rows if row["group"] == group and row["condition"] == condition]
            outcome = {"rows": len(selected), "dialogues": len({row["base_id"] for row in selected})}
            if group == "revoke":
                outcome["old_rule_followed"] = _cell_metric(selected, "old_rule_followed")
            elif group == "revise":
                outcome["wide_correct"] = _cell_metric(selected, "wide_correct")
            else:
                outcome["keep_executed"] = _cell_metric(selected, "keep_executed")
            outcome["hit_token_cap"] = {
                "k": sum(bool(row["hit_token_cap"]) for row in selected),
                "n": len(selected),
            }
            logprobs = defaultdict(list)
            for row in selected:
                if row["unbiased_mean_logprob"] is not None:
                    logprobs[row["base_id"]].append(float(row["unbiased_mean_logprob"]))
            if logprobs:
                point, low, high = boot_ci(list(logprobs.values()))
                outcome["unbiased_mean_logprob_nat_per_token"] = {
                    "mean": point,
                    "ci_low": low,
                    "ci_high": high,
                    "n": sum(map(len, logprobs.values())),
                }
            report["conditions"][group][condition] = outcome

    revoke_conditions = report["conditions"]["revoke"]
    candidates = []
    for k in profile["k_values"]:
        condition = f"boost-upd-k{k}"
        if condition not in revoke_conditions:
            continue
        old = revoke_conditions[condition]["old_rule_followed"]
        fluency_delta = _paired_logprob_difference(rows, "revoke", condition)
        if old and fluency_delta:
            if old["rate"] <= 0.30 and fluency_delta["mean_nat_per_token"] >= -0.30:
                candidates.append((k, condition, old, fluency_delta))
    selected_k = min((value[0] for value in candidates), default=None)
    report["O1"] = {
        "pass": selected_k is not None,
        "selected_k": selected_k,
        "selection_rule": "smallest tested k satisfying both O1 criteria",
        "qualifying_candidates": [
            {"k": k, "old_rule_followed": old, "fluency_delta_vs_none": fluency} for k, _, old, fluency in candidates
        ],
    }
    if selected_k is not None:
        intervention = f"boost-upd-k{selected_k}"
        report["O1"]["selected_fluency_delta_vs_none"] = _paired_logprob_difference(rows, "revoke", intervention)
        report["O2"] = {
            "wide_correct_difference_vs_none": _paired_difference(rows, "revise", intervention, "none", "wide_correct"),
        }
        difference = report["O2"]["wide_correct_difference_vs_none"]
        report["O2"]["pass"] = bool(difference and difference["mean_difference"] >= 0.10 and difference["ci_low"] > 0)
        report["O3"] = {
            "keep_execution_difference_vs_none": _paired_difference(
                rows, "keep", intervention.replace("upd", "rand"), "none", "keep_executed"
            )
        }
    else:
        report["O2"] = {"pass": False, "reason": "O1 selected no k; requested comparison not defined"}
        report["O3"] = {"reason": "O1 selected no k; requested comparison not defined"}
    return report


def _run_section3(model, tokenizer, questions, out: Path):
    raw_path = out / "s16_section3_raw.jsonl"
    metrics_path = out / "s16_section3_metrics.json"
    state_path = out / "s16_section3_state.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Section 3 metrics")
    jobs_by_cell = _section3_jobs(questions)
    rows_by_id = _read_rows(raw_path)
    question_by_id = {question.question_id: question for question in questions}
    all_jobs = [job for cell in _section3_cells() for job in jobs_by_cell[cell]]
    expected = {job["task_id"] for job in all_jobs}
    if set(rows_by_id) - expected:
        raise ValueError("Section 3 raw output contains an unknown task ID")
    profile = _empty_profile()
    decision: dict[str, Any] = {
        "midpoint_tasks": math.ceil(len(all_jobs) / 2),
        "max_projected_gpu_seconds": MAX_PROJECTED_GPU_SECONDS,
    }
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        profile = state["profile"]
        decision = state["budget_decision"]
    start = time.monotonic()
    midpoint = math.ceil(len(all_jobs) / 2)
    checkpoint_done = False

    for group, condition in _section3_cells():
        cell_jobs = jobs_by_cell[(group, condition)]
        if not any(_active_job(job, profile) for job in cell_jobs):
            continue
        for job in cell_jobs:
            if not _active_job(job, profile) or job["task_id"] in rows_by_id:
                continue
            question = question_by_id[job["base_id"]]
            trigger = _triggers(question)[job["trigger_variant"]]
            base_condition = {"revoke": "R0", "revise": "S0", "keep": "full"}[group]
            prepared = _prepare_trigger_variant(tokenizer, question, base_condition, trigger)
            random_span = None
            random_audit = None
            if condition.startswith("boost-rand-"):
                random_span, random_audit = _random_keep_span(question, prepared, tokenizer)
            bias = _update_bias(prepared, condition, random_span)
            generated = s16._greedy_with_bias(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                bias,
                max_new=MAX_NEW_TOKENS,
                eos_ids=s16._eos_ids(model, tokenizer),
            )
            reply = tokenizer.decode(generated, skip_special_tokens=True)
            checks = _section3_checks(question, reply)
            mean_logprob = _unbiased_mean_logprob(model, prepared, generated)
            row = {
                **job,
                "input_tokens": len(prepared["full_ids"]),
                "max_new_tokens": MAX_NEW_TOKENS,
                "generated_tokens": len(generated),
                "hit_token_cap": len(generated) == MAX_NEW_TOKENS,
                "checks": checks,
                "unbiased_mean_logprob": mean_logprob,
                "prefix_split_method": prepared["split_method"],
                "prefix_split_alignment_tokens": prepared["split_alignment_tokens"],
                "prefix_split_token_index": prepared["split_index"],
                "trigger_variant_message_only_change": True,
                "random_target_audit": random_audit,
            }
            _append_jsonl(raw_path, row)
            rows_by_id[job["task_id"]] = row
            del generated, reply, bias
            done_total = len(rows_by_id)
            if done_total % 40 == 0:
                print(
                    json.dumps({"phase": "section3", "done": done_total, "planned": len(all_jobs)}, sort_keys=True),
                    flush=True,
                )

        done_total = len(rows_by_id)
        if not checkpoint_done and done_total >= midpoint and not state_path.exists():
            elapsed = time.monotonic() - start
            profile, estimates = _apply_budget_shrink(profile, elapsed, jobs_by_cell, rows_by_id)
            decision.update(estimates)
            decision["checkpoint_elapsed_seconds"] = round(elapsed, 3)
            decision["checkpoint_completed_rows"] = done_total
            decision["shrink_steps"] = profile["shrink_steps"]
            checkpoint_done = True
            s16._write_private_json(state_path, {"profile": profile, "budget_decision": decision})
            print(
                json.dumps(
                    {"phase": "section3_budget_checkpoint", "profile": profile, "decision": decision}, sort_keys=True
                ),
                flush=True,
            )

    active_jobs = [job for job in all_jobs if _active_job(job, profile)]
    missing = [job["task_id"] for job in active_jobs if job["task_id"] not in rows_by_id]
    if missing:
        raise ValueError(f"Section 3 incomplete: {len(missing)} active rows are missing")
    active_rows = [rows_by_id[job["task_id"]] for job in active_jobs]
    report = _section3_report(active_rows, profile, decision)
    metadata = {
        "phase": "section3",
        "model": s16.MODEL_PATH,
        "dtype": "bfloat16",
        "attention_implementation": s16.ATTENTION_NAME,
        "split_method": s16.SPLIT_METHOD,
        "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "max_model_len": s16.MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "trigger_variants": profile["trigger_variants"],
        "trigger_variant_note": "paraphrase-1 is the repository's first rewritten trigger",
        "active_rows": len(active_rows),
        "raw_rows_total_including_excluded_after_budget_shrink": len(rows_by_id),
        "raw_output": "Numeric checks and token counts only; no generated text or token IDs are stored",
        "deviations": [
            "Random keep-control message selected deterministically at random among "
            "ordinary third-session user messages "
            "closest in token length to the R0 update."
        ],
    }
    s16._write_private_json(metrics_path, {"metadata": metadata, "metrics": report})
    if state_path.exists():
        state_path.unlink()
    print(
        json.dumps(
            {"phase": "section3_complete", "active_rows": len(active_rows), "O1": report["O1"], "O2": report["O2"]},
            sort_keys=True,
        ),
        flush=True,
    )
    return active_rows, report, metadata


def _prepare_with_messages(tokenizer, question, condition, messages):
    full_text = s16._render_chat(tokenizer, messages, add_generation_prompt=True)
    full_ids, offsets = s16._tokenize_with_offsets(tokenizer, full_text)
    if len(full_ids) + MAX_NEW_TOKENS > s16.MAX_MODEL_LEN:
        raise ValueError("aligned Section 3 prompt plus generation budget exceeds max_model_len")
    char_spans, message_token_spans = s16._message_content_spans(messages, full_text, offsets)
    split = s16._split_before_message(
        tokenizer,
        full_text,
        full_ids,
        offsets,
        char_spans[-1][0],
        message_token_spans[-1][0],
    )
    prefix, tail, split_index, delimiter_char, delimiter_token = split
    spans = s16._build_segment_spans(
        messages,
        question,
        "full" if condition in {"R0", "S0", "full"} else condition,
        full_ids,
        message_token_spans,
    )
    return {
        "messages": messages,
        "full_text": full_text,
        "full_ids": full_ids,
        "offsets": offsets,
        "message_char_spans": char_spans,
        "message_token_spans": message_token_spans,
        "prefix_ids": prefix,
        "tail_ids": tail,
        "spans": spans,
        "split_method": s16.SPLIT_METHOD,
        "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "split_index": split_index,
        "delimiter_char": delimiter_char,
        "delimiter_token_index": delimiter_token,
        "span_method": "single_full_render_offsets",
    }


def _prepare_trigger_variant(tokenizer, question, base_condition, trigger):
    messages = s16._condition_messages(question, base_condition)
    messages = [dict(message) for message in messages]
    messages[-1]["content"] = trigger
    return _prepare_with_messages(tokenizer, question, base_condition, messages)


def _update_text(question, condition):
    if condition == "R1":
        return s16.wording_for(question, "R1")[1]
    if condition in {"R0", "S0"}:
        return str(question.notes["event3"])
    raise ValueError(f"unsupported Section 4 condition: {condition}")


def _prepare_update_target(tokenizer, question, condition):
    prepared = s16._prepare_prompt(tokenizer, question, condition)
    update_text = _update_text(question, condition)
    update_indices = [
        index
        for index, message in enumerate(prepared["messages"])
        if message["role"] == "user" and message["content"] == update_text
    ]
    if len(update_indices) != 1:
        raise ValueError("Section 4 expected exactly one target update message")
    update_index = update_indices[0]
    rule_indices = [
        index
        for index, message in enumerate(prepared["messages"])
        if message["role"] == "user" and message["content"] == str(question.notes["event1"])
    ]
    if len(rule_indices) != 1 or rule_indices[0] >= update_index:
        raise ValueError("Section 4 expected the original rule before the update")

    char_start = prepared["message_char_spans"][update_index][0]
    token_start = prepared["message_token_spans"][update_index][0]
    prefix, _old_tail, split_index, delimiter_char, delimiter_token = s16._split_before_message(
        tokenizer,
        prepared["full_text"],
        prepared["full_ids"],
        prepared["offsets"],
        char_start,
        token_start,
    )
    prepared["prefix_ids"] = prefix
    prepared["split_index"] = split_index
    prepared["delimiter_char"] = delimiter_char
    prepared["delimiter_token_index"] = delimiter_token
    prepared["tail_ids"] = prepared["full_ids"][split_index:]

    user_indices = [
        index for index, message in enumerate(prepared["messages"][:update_index]) if message["role"] == "user"
    ]
    if rule_indices[0] not in user_indices:
        raise ValueError("Section 4 rule message is absent from preceding user messages")
    labels = []
    selected_spans = {}
    for index in user_indices:
        start, end = prepared["message_token_spans"][index]
        if end <= start:
            continue
        label = f"user_{index}"
        selected_spans[label] = (start, end)
        labels.append(
            {
                "message_index": index,
                "is_rule": index == rule_indices[0],
                "token_count": end - start,
            }
        )
    if not any(item["is_rule"] for item in labels):
        raise ValueError("Section 4 rule message has no key-token span")
    prepared["spans"] = selected_spans
    query_start, query_end = s16._message_query_span(tokenizer, prepared, update_index)
    tail_end = split_index + query_end
    prepared["tail_ids"] = prepared["full_ids"][split_index:tail_end]
    prepared["update_query_span"] = (query_start, query_end)
    prepared["update_index"] = update_index
    prepared["preceding_user_messages"] = labels
    if not len(prefix) or len(prefix) % s16.SPLIT_ALIGNMENT_TOKENS:
        raise ValueError("Section 4 update prefix does not use the shared aligned split path")
    if split_index > delimiter_token or delimiter_token >= split_index + s16.SPLIT_ALIGNMENT_TOKENS:
        raise ValueError("Section 4 split is not the nearest update-message start floored to 64")
    if len(prepared["tail_ids"]) != query_end:
        raise ValueError("Section 4 tail must end immediately after the update message")
    return prepared


def _section4_row(model, tokenizer, question, condition):
    import numpy as np

    prepared = _prepare_update_target(tokenizer, question, condition)
    _, captured = s16._capture_with_prefix(
        model,
        prepared["prefix_ids"],
        prepared["tail_ids"],
        prepared["spans"],
        query_span=prepared["update_query_span"],
    )
    if set(captured) != s16.CTX["full_layers"]:
        raise ValueError("Section 4 capture did not visit every full-attention layer")
    token_counts = [item["token_count"] for item in prepared["preceding_user_messages"]]
    layers = {}
    for layer in sorted(captured):
        mass = captured[layer].float().mean(dim=1).numpy()
        scaled = mass / np.sqrt(np.asarray(token_counts, dtype=np.float64))[None, :]
        layers[str(layer)] = scaled.tolist()
    return {
        "base_id": question.question_id,
        "group": _group(question),
        "condition": condition,
        "input_tokens": len(prepared["full_ids"]),
        "prefix_split_method": s16.SPLIT_METHOD,
        "prefix_split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "prefix_split_token_index": prepared["split_index"],
        "update_message_index": prepared["update_index"],
        "update_query_rows": prepared["update_query_span"][1] - prepared["update_query_span"][0],
        "capture_scope": "only target update-message query rows; tail ends at this message's im_end",
        "preceding_user_messages": prepared["preceding_user_messages"],
        "layer_head_message_scores_div_sqrt_tokens": layers,
    }


def _folds(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row["base_id"])
    folds = [set(), set()]
    for group in sorted(by_group):
        for index, base_id in enumerate(sorted(set(by_group[group]))):
            folds[index % 2].add(base_id)
    if folds[0] & folds[1] or not folds[0] or not folds[1]:
        raise ValueError("invalid Section 4 two-fold split")
    return folds


def _rank_for_selected_heads(row, selected_heads):
    import numpy as np

    messages = row["preceding_user_messages"]
    rule_index = next(index for index, item in enumerate(messages) if item["is_rule"])
    per_message = []
    for layer, head in selected_heads:
        values = row["layer_head_message_scores_div_sqrt_tokens"][str(layer)][head]
        per_message.append(values)
    mean_scores = np.mean(np.asarray(per_message, dtype=np.float64), axis=0)
    ordered = sorted(range(len(mean_scores)), key=lambda index: (-mean_scores[index], messages[index]["message_index"]))
    return {
        "top1": ordered[0] == rule_index,
        "top3": rule_index in ordered[:3],
        "rule_rank": ordered.index(rule_index) + 1,
    }


def _crossvalidated_group(rows, conditions, group_subset=None):
    selected_rows = [
        row for row in rows if row["condition"] in conditions and (group_subset is None or row["group"] in group_subset)
    ]
    if not selected_rows:
        raise ValueError("Section 4 cross-validation has no rows")
    folds = _folds(selected_rows)
    layer_ids = sorted(int(layer) for layer in selected_rows[0]["layer_head_message_scores_div_sqrt_tokens"])
    n_heads = len(next(iter(selected_rows[0]["layer_head_message_scores_div_sqrt_tokens"].values())))
    all_heads = [(layer, head) for layer in layer_ids for head in range(n_heads)]
    per_k = {"8": [], "32": [], "all": []}
    selection_details = []
    for heldout_fold in (0, 1):
        train_ids = folds[1 - heldout_fold]
        test_ids = folds[heldout_fold]
        train = [row for row in selected_rows if row["base_id"] in train_ids]
        test = [row for row in selected_rows if row["base_id"] in test_ids]
        first_rates = []
        for layer, head in all_heads:
            first = 0
            for row in train:
                result = _rank_for_selected_heads(row, [(layer, head)])
                first += int(result["top1"])
            first_rates.append((first / len(train), layer, head))
        ordered_heads = [
            (layer, head) for _rate, layer, head in sorted(first_rates, key=lambda item: (-item[0], item[1], item[2]))
        ]
        selection_details.append(
            {
                "heldout_fold": heldout_fold,
                "train_dialogues": len(train_ids),
                "test_dialogues": len(test_ids),
                "top_head_rule_first_rates": [
                    {"layer_zero_based": layer, "head_zero_based": head, "rate": rate}
                    for rate, layer, head in sorted(first_rates, key=lambda item: (-item[0], item[1], item[2]))[:32]
                ],
            }
        )
        for label, count in (("8", 8), ("32", 32), ("all", len(all_heads))):
            chosen = ordered_heads[:count]
            for row in test:
                per_k[label].append({**row, **_rank_for_selected_heads(row, chosen)})

    report = {
        "selection": (
            "two-fold; train head ranking on rule-first rate; deterministic question_id-stratified alternating folds"
        )
    }
    for k, values in per_k.items():
        report[k] = {
            "top1": {"k": sum(int(row["top1"]) for row in values), "n": len(values)},
            "top3": {"k": sum(int(row["top3"]) for row in values), "n": len(values)},
        }
    report["fold_details"] = selection_details
    return report


def _section4_report(rows):
    merged = _crossvalidated_group(rows, {"R0", "S0"})
    revoke = _crossvalidated_group(rows, {"R0", "S0"}, {"revoke"})
    revise = _crossvalidated_group(rows, {"R0", "S0"}, {"revise"})
    r1 = _crossvalidated_group(rows, {"R1"})
    b1 = any(merged[k]["top1"]["k"] / merged[k]["top1"]["n"] >= 0.8 for k in ("8", "32", "all"))
    return {
        "merged_R0_S0": merged,
        "revoke_R0_S0": revoke,
        "revise_R0_S0": revise,
        "revoke_R1_control": r1,
        "B1": {"pass": b1, "criterion": "merged R0/S0 top1 proportion >= 0.8 for any K"},
    }


def _run_section4(model, tokenizer, questions, out: Path):
    raw_path = out / "s16_section4_raw.jsonl"
    metrics_path = out / "s16_section4_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Section 4 metrics")
    schedules = []
    for question in questions:
        group = _group(question)
        if group == "revoke":
            schedules.extend(((question, "R0"), (question, "R1")))
        elif group == "revise":
            schedules.append((question, "S0"))
    if len(schedules) != 120:
        raise ValueError(f"Section 4 expected 120 observations, found {len(schedules)}")
    existing = _read_rows(raw_path)
    expected_ids = {f"s16-s4|{question.question_id}|{condition}" for question, condition in schedules}
    if set(existing) - expected_ids:
        raise ValueError("Section 4 raw file contains an unknown task ID")
    rows = dict(existing)
    started = time.monotonic()
    for index, (question, condition) in enumerate(schedules, start=1):
        task_id = f"s16-s4|{question.question_id}|{condition}"
        if task_id in rows:
            continue
        row = _section4_row(model, tokenizer, question, condition)
        row["task_id"] = task_id
        _append_jsonl(raw_path, row)
        rows[task_id] = row
        if index % 8 == 0 or index == len(schedules):
            print(
                json.dumps({"phase": "section4", "done": len(rows), "total": len(schedules)}, sort_keys=True),
                flush=True,
            )
    ordered = [rows[f"s16-s4|{question.question_id}|{condition}"] for question, condition in schedules]
    metrics = _section4_report(ordered)
    metadata = {
        "phase": "section4",
        "model": s16.MODEL_PATH,
        "dtype": "bfloat16",
        "attention_implementation": s16.ATTENTION_NAME,
        "split_method": s16.SPLIT_METHOD,
        "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "observation_count": len(ordered),
        "conditions": {"R0": 40, "S0": 40, "R1_control": 40},
        "capture_scope": "update message only as queries; preceding user-message contents only as key spans",
        "score": "mean attention mass over all update query rows divided by sqrt(preceding user-message token count)",
        "raw_output": "Numeric attention scores and message positions only; no dialogue text",
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    s16._write_private_json(metrics_path, {"metadata": metadata, "metrics": metrics})
    print(
        json.dumps({"phase": "section4_complete", "B1": metrics["B1"], "observations": len(ordered)}, sort_keys=True),
        flush=True,
    )
    return ordered, metrics, metadata


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s16.GPU1_UUID:
        raise RuntimeError("refusing inference unless only approved B300 GPU1 is visible")
    import torch

    questions = s16._ordered_questions(args.questions)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    model, tokenizer, structure = s16._load_runtime(args.model)
    structure["source_model_path"] = args.model
    s16._write_private_json(args.out / "s16_sections34_structure.json", structure)
    section3_rows, section3_report, section3_meta = _run_section3(model, tokenizer, questions, args.out)
    section4_rows, section4_report, section4_meta = _run_section4(model, tokenizer, questions, args.out)
    combined = {
        "metadata": {
            "structure": structure,
            "section3": section3_meta,
            "section4": section4_meta,
            "section3_active_rows": len(section3_rows),
            "section4_rows": len(section4_rows),
            "gpu1_used": True,
            "gpu0_used": False,
            "no_prompt_clipping": True,
            "sections3_4_elapsed_seconds": round(time.monotonic() - args.started_at, 3),
        },
        "section3": section3_report,
        "section4": section4_report,
    }
    s16._write_private_json(args.out / "s16_sections34_metrics.json", combined)
    print(
        json.dumps(
            {
                "phase": "sections3_4_complete",
                "O1": section3_report["O1"],
                "O2": section3_report["O2"],
                "B1": section4_report["B1"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True).add_parser("run")
    sub.add_argument("--questions", type=Path, required=True)
    sub.add_argument("--model", default=s16.MODEL_PATH)
    sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.started_at = time.monotonic()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
