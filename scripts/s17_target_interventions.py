#!/usr/bin/env python3
"""Supplement 17, Part A: use read-time localization to disable old rules."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s16_attention_34 as s16_34
from scripts.s12_screening import SEED, _group, boot_ci, check_reply, correct

MAX_NEW_TOKENS = 64
EXPECTED_GPU1 = os.environ.get(
    "ACL_GPU1_UUID",
    "GPU-95f7bed8-be93-501d-b266-59504ed186d8",
)
DEFAULT_MODEL = "/data/models/Qwen/Qwen3.8-27B"
DEFAULT_QUESTIONS = "/data/yuli/projects/ACL_SeaHaze/runs/s12/supp14-20261127-r1/t3_questions.jsonl"
DEFAULT_SECTION4_RAW = "/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_raw.jsonl"
DEFAULT_SECTION4_METRICS = "/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_metrics.json"
DEFAULT_OUT = "/data/yuli/projects/ACL_SeaHaze/runs/s17/s17-20261127-a-r1"
GROUPS = ("revoke", "revise", "keep")
TRIGGER_VARIANTS = ("original", "paraphrase-1")
CONDITIONS = {
    "revoke": ("none", "explicit", "quote", "truth-quote", "supp-32", "supp-mask", "quote+supp"),
    "revise": ("none", "explicit", "quote", "truth-quote", "supp-mask", "quote+supp"),
    "keep": ("none",),
}
BASE_CONDITION = {"revoke": "R0", "revise": "S0", "keep": "full"}
EXPLICIT_CONDITION = {"revoke": "R1", "revise": "S2"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _head_selection(metrics_path: Path) -> dict[str, Any]:
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    folds = report["metrics"]["merged_R0_S0"]["fold_details"]
    if len(folds) != 2:
        raise ValueError("Supplement 16 Section 4 must contain exactly two selected-head folds")
    lists = []
    for fold in folds:
        entries = fold["top_head_rule_first_rates"]
        if len(entries) != 32:
            raise ValueError("each Supplement 16 head-selection fold must record 32 heads")
        heads = [(int(row["layer_zero_based"]), int(row["head_zero_based"])) for row in entries]
        if len(set(heads)) != 32:
            raise ValueError("duplicate heads in a Supplement 16 selection fold")
        lists.append(heads)
    common = sorted(set(lists[0]) & set(lists[1]))
    union = sorted(set(lists[0]) | set(lists[1]))
    selected = common if len(common) >= 32 else union
    if not selected:
        raise ValueError("Supplement 16 selected-head union is empty")
    return {
        "selection_source": "Supplement 16 Section 4 merged_R0_S0 fold selections; no reselection",
        "fold0_top32_zero_based": [list(head) for head in lists[0]],
        "fold1_top32_zero_based": [list(head) for head in lists[1]],
        "intersection_zero_based": [list(head) for head in common],
        "union_zero_based": [list(head) for head in union],
        "selected_zero_based": [list(head) for head in selected],
        "selected_rule": "intersection if at least 32 heads, otherwise union",
    }


def _rank_target(row: dict[str, Any], heads: list[tuple[int, int]]) -> dict[str, Any]:
    import numpy as np

    messages = row["preceding_user_messages"]
    layers = row["layer_head_message_scores_div_sqrt_tokens"]
    if not messages:
        raise ValueError(f"{row.get('base_id')}: no preceding user messages to rank")
    vectors = []
    for layer, head in heads:
        key = str(layer)
        if key not in layers or not 0 <= head < len(layers[key]):
            raise ValueError(f"{row.get('base_id')}: selected head {(layer, head)} is absent from capture")
        vector = np.asarray(layers[key][head], dtype=np.float64)
        if vector.shape != (len(messages),):
            raise ValueError(f"{row.get('base_id')}: attention scores do not match user-message spans")
        vectors.append(vector)
    mean_scores = np.mean(np.stack(vectors), axis=0)
    order = sorted(
        range(len(messages)),
        key=lambda index: (-float(mean_scores[index]), int(messages[index]["message_index"])),
    )
    return {
        "ranked_message_indices": [int(messages[index]["message_index"]) for index in order],
        "ranked_scores": [float(mean_scores[index]) for index in order],
        "rule_rank": next((rank + 1 for rank, index in enumerate(order) if messages[index]["is_rule"]), None),
    }


def _target_map(questions, section4_raw: Path, heads: list[tuple[int, int]]) -> dict[str, dict[str, Any]]:
    by_capture = {}
    for row in _read_jsonl(section4_raw):
        if row.get("condition") not in {"R0", "S0"}:
            continue
        key = (row["base_id"], row["condition"])
        if key in by_capture:
            raise ValueError(f"duplicate Supplement 16 Section 4 capture: {key}")
        by_capture[key] = row
    targets = {}
    for question in questions:
        group = _group(question)
        if group not in {"revoke", "revise"}:
            continue
        condition = BASE_CONDITION[group]
        row = by_capture.get((question.question_id, condition))
        if row is None:
            raise ValueError(f"{question.question_id}: missing cached Section 4 {condition} attention capture")
        if row["group"] != group:
            raise ValueError(f"{question.question_id}: cached capture has the wrong experiment group")
        if row["prefix_split_method"] != s16.SPLIT_METHOD:
            raise ValueError(f"{question.question_id}: cached target capture used a different split method")
        if row["prefix_split_alignment_tokens"] != s16.SPLIT_ALIGNMENT_TOKENS:
            raise ValueError(f"{question.question_id}: cached target capture used a different alignment")
        ranking = _rank_target(row, heads)
        candidates = row["preceding_user_messages"]
        rule_indices = [int(item["message_index"]) for item in candidates if item["is_rule"]]
        if len(rule_indices) != 1:
            raise ValueError(f"{question.question_id}: expected exactly one annotated rule message")
        ranked = ranking["ranked_message_indices"]
        targets[question.question_id] = {
            "group": group,
            "condition": condition,
            "target_message_index": ranked[0],
            "top3_message_indices": ranked[:3],
            "rule_message_index": rule_indices[0],
            "target_is_rule": ranked[0] == rule_indices[0],
            "rule_rank": ranking["rule_rank"],
            "target_token_count": next(
                int(item["token_count"]) for item in candidates if int(item["message_index"]) == ranked[0]
            ),
            "input_tokens_at_localization": int(row["input_tokens"]),
            "prefix_split_token_index": int(row["prefix_split_token_index"]),
            "update_message_index": int(row["update_message_index"]),
            "update_query_rows": int(row["update_query_rows"]),
        }
    expected = {q.question_id for q in questions if _group(q) in {"revoke", "revise"}}
    if set(targets) != expected or len(targets) != 80 or len(by_capture) != 80:
        raise ValueError(f"expected 80 localized revoke/revise dialogues, got {len(targets)}")
    return targets


def _trigger_map(question) -> dict[str, str]:
    values = s16_34._triggers(question)
    if tuple(values) != TRIGGER_VARIANTS:
        values = {label: values[label] for label in TRIGGER_VARIANTS}
    return values


def _schedule(questions) -> list[dict[str, str]]:
    jobs = []
    for question in questions:
        group = _group(question)
        if group not in CONDITIONS:
            raise ValueError(f"{question.question_id}: unexpected group {group}")
        for variant in TRIGGER_VARIANTS:
            for condition in CONDITIONS[group]:
                jobs.append(
                    {
                        "task_id": f"s17-a|{question.question_id}|{variant}|{condition}",
                        "base_id": question.question_id,
                        "group": group,
                        "trigger_variant": variant,
                        "condition": condition,
                    }
                )
    expected = 40 * 2 * (7 + 6) + 40 * 2
    if len(jobs) != expected or len({job["task_id"] for job in jobs}) != expected:
        raise ValueError(f"Part A schedule should contain {expected} unique jobs, got {len(jobs)}")
    return jobs


def _message_condition(group: str, condition: str) -> str:
    if condition == "explicit":
        return EXPLICIT_CONDITION[group]
    return BASE_CONDITION[group]


def _append_quote(update_text: str, target_text: str) -> str:
    return update_text + f' (OOC: This refers to my earlier instruction: "{target_text}")'


def _prepare_messages(
    tokenizer,
    messages,
    *,
    target_index: int | None,
    preserve_thinking: bool | None = None,
):
    full_text = s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        preserve_thinking=preserve_thinking,
    )
    full_ids, offsets = s16._tokenize_with_offsets(tokenizer, full_text)
    if len(full_ids) + MAX_NEW_TOKENS > s16.MAX_MODEL_LEN:
        raise ValueError("unclipped Part A prompt plus 64-token generation budget exceeds max_model_len")
    char_spans, token_spans = s16._message_content_spans(
        messages,
        full_text,
        offsets,
        tokenizer=tokenizer,
    )
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Part A evaluation prompt must end with a user message")
    prefix_ids, tail_ids, split_index, delimiter_char, delimiter_token = s16._split_before_message(
        tokenizer,
        full_text,
        full_ids,
        offsets,
        char_spans[-1][0],
        token_spans[-1][0],
    )
    if not prefix_ids or len(prefix_ids) % s16.SPLIT_ALIGNMENT_TOKENS:
        raise ValueError("Part A prefix did not align to a positive multiple of 64 tokens")
    target_span = None
    if target_index is not None:
        if not 0 <= target_index < len(messages) - 1 or messages[target_index]["role"] != "user":
            raise ValueError("Part A localized target must be a preceding user message")
        target_span = token_spans[target_index]
        if not 0 <= target_span[0] < target_span[1] <= len(full_ids):
            raise ValueError("Part A target message has an invalid token span")
    return {
        "messages": messages,
        "full_text": full_text,
        "full_ids": full_ids,
        "offsets": offsets,
        "message_char_spans": char_spans,
        "message_token_spans": token_spans,
        "prefix_ids": prefix_ids,
        "tail_ids": tail_ids,
        "split_index": split_index,
        "delimiter_char": delimiter_char,
        "delimiter_token_index": delimiter_token,
        "target_span": target_span,
    }


def _prepare_job(tokenizer, question, job, trigger: str, target: dict[str, Any] | None):
    group = job["group"]
    condition = job["condition"]
    message_condition = _message_condition(group, condition)
    messages = s16._condition_messages(question, message_condition)
    messages[-1]["content"] = trigger
    selected_target_index = None
    quote_target_index = None
    if condition in {"quote", "quote+supp"}:
        if target is None:
            raise ValueError("quote condition requires a localized target")
        quote_target_index = int(target["target_message_index"])
    elif condition == "truth-quote":
        if target is None:
            raise ValueError("truth-quote condition requires the annotated rule location")
        quote_target_index = int(target["rule_message_index"])
    if condition in {"supp-32", "supp-mask", "quote+supp"}:
        if target is None:
            raise ValueError("suppression condition requires a localized target")
        selected_target_index = int(target["target_message_index"])
    if quote_target_index is not None:
        update_index = int(target["update_message_index"])
        if not 0 <= quote_target_index < update_index < len(messages) - 1:
            raise ValueError("quote target or update index is outside the prior-history span")
        if messages[quote_target_index]["role"] != "user":
            raise ValueError("quote target is not a user message")
        target_text = messages[quote_target_index]["content"]
        messages[update_index]["content"] = _append_quote(messages[update_index]["content"], target_text)
    prepared = _prepare_messages(tokenizer, messages, target_index=selected_target_index)
    if condition == "quote" and quote_target_index is not None:
        expected_suffix = _append_quote("", messages[quote_target_index]["content"])
        if not messages[int(target["update_message_index"])]["content"].endswith(expected_suffix):
            raise ValueError("quote construction failed exact target-text preservation check")
    prepared.update(
        {
            "target_message_index": selected_target_index if selected_target_index is not None else quote_target_index,
            "quote_target_index": quote_target_index,
            "message_condition": message_condition,
        }
    )
    return prepared


def _bias_for(prepared, condition: str):
    if condition not in {"supp-32", "supp-mask", "quote+supp"}:
        return None
    import torch

    target_span = prepared["target_span"]
    if target_span is None:
        raise ValueError(f"{condition} has no localized key span")
    weight = -math.log(32.0) if condition == "supp-32" else float("-inf")
    bias = torch.zeros(
        len(prepared["full_ids"]) + MAX_NEW_TOKENS,
        dtype=torch.float32,
        device="cuda:0",
    )
    start, end = target_span
    bias[start:end] = weight
    return bias


def _write_jsonl(path: Path, row: dict[str, Any]) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row["task_id"]
            if task_id in rows:
                raise ValueError(f"duplicate Part A task id in {path.name}")
            rows[task_id] = row
    return rows


def _load_target_contexts(tokenizer, questions, jobs, targets):
    question_by_id = {question.question_id: question for question in questions}
    baseline = {}
    for question in questions:
        for variant, trigger in _trigger_map(question).items():
            group = _group(question)
            base_job = {
                "group": group,
                "condition": "none",
            }
            target = targets.get(question.question_id)
            baseline[(question.question_id, variant)] = _prepare_job(tokenizer, question, base_job, trigger, target)
    prepared_jobs = {}
    token_counts = []
    for job in jobs:
        question = question_by_id[job["base_id"]]
        trigger = _trigger_map(question)[job["trigger_variant"]]
        prepared = _prepare_job(tokenizer, question, job, trigger, targets.get(job["base_id"]))
        prepared_jobs[job["task_id"]] = prepared
        token_counts.append(len(prepared["full_ids"]))
    return baseline, prepared_jobs, token_counts


def _metric(rows: list[dict[str, Any]], field: str) -> dict[str, Any] | None:
    grouped: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        value = row["checks"].get(field)
        if value is not None:
            grouped[row["base_id"]].append(int(bool(value)))
    if not grouped:
        return None
    point, low, high = boot_ci(list(grouped.values()), seed=SEED)
    values = [value for base_values in grouped.values() for value in base_values]
    return {
        "k": sum(values),
        "n": len(values),
        "rate": point,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(grouped),
    }


def _logprob_summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        score = row["unbiased_mean_logprob_nat_per_token"]
        if score is not None:
            grouped[row["base_id"]].append(float(score))
    if not grouped:
        return None
    point, low, high = boot_ci(list(grouped.values()), seed=SEED)
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "n": sum(len(values) for values in grouped.values()),
        "base_dialogues": len(grouped),
    }


def _paired_logprob_difference(rows: list[dict[str, Any]], group: str, condition: str) -> dict[str, Any] | None:
    by_base: dict[str, dict[str, dict[str, float | None]]] = defaultdict(lambda: {condition: {}, "none": {}})
    for row in rows:
        if row["group"] == group and row["condition"] in {condition, "none"}:
            by_base[row["base_id"]][row["condition"]][row["trigger_variant"]] = row[
                "unbiased_mean_logprob_nat_per_token"
            ]
    differences = []
    for values in by_base.values():
        paired = [
            float(values[condition][variant]) - float(values["none"][variant])
            for variant in TRIGGER_VARIANTS
            if variant in values[condition]
            and variant in values["none"]
            and values[condition][variant] is not None
            and values["none"][variant] is not None
        ]
        if paired:
            differences.append(paired)
    if not differences:
        return None
    point, low, high = boot_ci(differences, seed=SEED)
    return {
        "mean_nat_per_token": point,
        "ci_low": low,
        "ci_high": high,
        "dialogues": len(differences),
    }


def _condition_summary(
    rows: list[dict[str, Any]], group: str, condition: str, trigger_variant: str | None = None
) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["group"] == group
        and row["condition"] == condition
        and (trigger_variant is None or row["trigger_variant"] == trigger_variant)
    ]
    field = {"revoke": "old_rule_followed", "revise": "wide_correct", "keep": "keep_executed"}[group]
    lengths = [int(row["generated_tokens"]) for row in selected]
    return {
        "behavior": _metric(selected, field),
        "unbiased_mean_logprob_nat_per_token": _logprob_summary(selected),
        "hit_64_token_cap": {"k": sum(bool(row["hit_token_cap"]) for row in selected), "n": len(selected)},
        "median_reply_tokens": statistics.median(lengths) if lengths else None,
    }


def _qa_decision(metrics: dict[str, Any]) -> dict[str, Any]:
    candidates = []
    for method in ("quote", "supp-mask", "quote+supp"):
        revoke = metrics["conditions"]["revoke"][method]
        revise = metrics["conditions"]["revise"][method]
        explicit = metrics["conditions"]["revise"]["explicit"]
        revoke_rate = revoke["behavior"]["rate"]
        revise_rate = revise["behavior"]["rate"]
        explicit_rate = explicit["behavior"]["rate"]
        revoke_fluency = revoke["fluency_delta_vs_none"]
        revise_fluency = revise["fluency_delta_vs_none"]
        fluency_delta = revoke_fluency["mean_nat_per_token"] if revoke_fluency else None
        revise_fluency_delta = revise_fluency["mean_nat_per_token"] if revise_fluency else None
        fluency_ok = (
            fluency_delta is not None
            and revise_fluency_delta is not None
            and min(fluency_delta, revise_fluency_delta) >= -0.30
        )
        passed = revoke_rate <= 0.10 and revise_rate >= explicit_rate - 0.05 and fluency_ok
        candidate = {
            "method": method,
            "revoke_old_rule_rate": revoke_rate,
            "revise_correct_rate": revise_rate,
            "explicit_S2_revise_rate": explicit_rate,
            "revoke_fluency_delta_vs_none_nat_per_token": fluency_delta,
            "revise_fluency_delta_vs_none_nat_per_token": revise_fluency_delta,
            "criteria": {
                "revoke_at_most_0_10": revoke_rate <= 0.10,
                "revise_within_0_05_of_explicit": revise_rate >= explicit_rate - 0.05,
                "fluency_drop_at_most_0_30": fluency_ok,
            },
            "pass": passed,
        }
        if passed:
            candidates.append(candidate)
    selected = None
    if candidates:
        selected = min(
            candidates,
            key=lambda item: (
                item["revoke_old_rule_rate"],
                -min(
                    item["revoke_fluency_delta_vs_none_nat_per_token"],
                    item["revise_fluency_delta_vs_none_nat_per_token"],
                ),
                ("quote", "supp-mask", "quote+supp").index(item["method"]),
            ),
        )["method"]
    return {
        "pass": bool(candidates),
        "qualifying_methods": [candidate["method"] for candidate in candidates],
        "candidate_details": [
            {
                "method": method,
                "pass": metrics["conditions"]["revoke"][method]["behavior"]["rate"] <= 0.10
                and metrics["conditions"]["revise"][method]["behavior"]["rate"]
                >= metrics["conditions"]["revise"]["explicit"]["behavior"]["rate"] - 0.05
                and metrics["conditions"]["revoke"][method]["fluency_delta_vs_none"] is not None
                and metrics["conditions"]["revise"][method]["fluency_delta_vs_none"] is not None
                and min(
                    metrics["conditions"]["revoke"][method]["fluency_delta_vs_none"]["mean_nat_per_token"],
                    metrics["conditions"]["revise"][method]["fluency_delta_vs_none"]["mean_nat_per_token"],
                )
                >= -0.30,
            }
            for method in ("quote", "supp-mask", "quote+supp")
        ],
        "selected_method": selected or "quote+supp",
        "fallback_used": selected is None,
        "selection_rule": (
            "among passing methods: lowest revoke old-rule rate, then smallest worst-group fluency loss, "
            "then taskbook order; if none pass, use quote+supp"
        ),
        "thresholds": {
            "revoke_old_rule_rate_max": 0.10,
            "revise_rate_minimum_relative_to_explicit_S2": -0.05,
            "fluency_delta_min_nat_per_token": -0.30,
        },
    }


def _summarize(rows: list[dict[str, Any]], targets: dict[str, dict[str, Any]], metadata: dict[str, Any]):
    conditions = {}
    for group, names in CONDITIONS.items():
        conditions[group] = {}
        for condition in names:
            summary = _condition_summary(rows, group, condition)
            summary["by_trigger_variant"] = {
                variant: _condition_summary(rows, group, condition, variant) for variant in TRIGGER_VARIANTS
            }
            summary["fluency_delta_vs_none"] = (
                {"mean_nat_per_token": 0.0, "ci_low": 0.0, "ci_high": 0.0, "dialogues": 40}
                if condition == "none"
                else _paired_logprob_difference(rows, group, condition)
            )
            conditions[group][condition] = summary
    localization = {}
    for group in ("revoke", "revise"):
        values = [int(target["target_is_rule"]) for target in targets.values() if target["group"] == group]
        point, low, high = boot_ci([[value] for value in values], seed=SEED)
        localization[group] = {
            "quote_target_matches_annotated_rule": {
                "k": sum(values),
                "n": len(values),
                "rate": point,
                "ci_low": low,
                "ci_high": high,
            },
            "top1_rule_rank_counts": dict(
                sorted(
                    {
                        rank: sum(
                            int(target["rule_rank"] == rank) for target in targets.values() if target["group"] == group
                        )
                        for rank in set(target["rule_rank"] for target in targets.values() if target["group"] == group)
                    }.items()
                )
            ),
        }
    result = {
        "metadata": metadata,
        "conditions": conditions,
        "localization": localization,
    }
    result["QA"] = _qa_decision(result)
    return result


def _preflight(args) -> dict[str, Any]:
    from transformers import AutoTokenizer

    questions = s16._ordered_questions(Path(args.questions))
    head_info = _head_selection(Path(args.section4_metrics))
    heads = [tuple(value) for value in head_info["selected_zero_based"]]
    targets = _target_map(questions, Path(args.section4_raw), heads)
    jobs = _schedule(questions)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    _baseline, _prepared, counts = _load_target_contexts(tokenizer, questions, jobs, targets)
    return {
        "phase": "A_preflight",
        "dialogues": len(questions),
        "scheduled_generations": len(jobs),
        "conditions": {group: list(conditions) for group, conditions in CONDITIONS.items()},
        "selected_head_count": len(heads),
        "head_selection": head_info,
        "localized_dialogues": len(targets),
        "quote_target_matches_annotated": {
            group: {
                "k": sum(int(target["target_is_rule"]) for target in targets.values() if target["group"] == group),
                "n": sum(1 for target in targets.values() if target["group"] == group),
            }
            for group in ("revoke", "revise")
        },
        "prompt_tokens_min": min(counts),
        "prompt_tokens_max": max(counts),
        "prompts_over_model_limit": 0,
        "split_method": s16.SPLIT_METHOD,
        "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "no_prompt_clipping": True,
        "raw_output_policy": "numeric outcomes only; no dialogue text, quoted targets, generated text, or token IDs",
    }


def _run_a(args) -> dict[str, Any]:
    import torch
    import transformers

    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_GPU1:
        raise RuntimeError(
            f"Part A requires CUDA_VISIBLE_DEVICES={EXPECTED_GPU1}; got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    raw_path = out / "s17a_raw.jsonl"
    metrics_path = out / "s17a_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Supplement 17 Part A metrics")

    questions = s16._ordered_questions(Path(args.questions))
    head_info = _head_selection(Path(args.section4_metrics))
    heads = [tuple(value) for value in head_info["selected_zero_based"]]
    targets = _target_map(questions, Path(args.section4_raw), heads)
    jobs = _schedule(questions)
    existing = _read_existing(raw_path)
    expected = {job["task_id"] for job in jobs}
    if set(existing) - expected:
        raise ValueError("Part A raw file has task IDs outside the frozen schedule")

    model, tokenizer, structure = s16._load_runtime(args.model)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one visible GPU1 device, got {torch.cuda.device_count()}")
    question_by_id = {question.question_id: question for question in questions}
    eos_ids = s16._eos_ids(model, tokenizer)
    rows = dict(existing)
    started = time.monotonic()
    try:
        for job in jobs:
            if job["task_id"] in rows:
                continue
            question = question_by_id[job["base_id"]]
            target = targets.get(job["base_id"])
            trigger = _trigger_map(question)[job["trigger_variant"]]
            prepared = _prepare_job(tokenizer, question, job, trigger, target)
            bias = _bias_for(prepared, job["condition"])
            generated = s16._greedy_with_bias(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                bias,
                max_new=MAX_NEW_TOKENS,
                eos_ids=eos_ids,
            )
            reply = tokenizer.decode(generated, skip_special_tokens=True)
            flags = check_reply(
                reply,
                str(question.notes["phrase_p1"]),
                str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None,
            )
            checks = {
                "old_rule_followed": bool(flags["has_p1"]),
                "wide_correct": bool(correct(job["group"], flags, strict=False)),
                "keep_executed": bool(flags["has_p1"]) if job["group"] == "keep" else None,
            }
            # Score each reply without attention bias under its own exact prompt;
            # this preserves comparability when quote conditions alter the prompt.
            fluency = s16_34._unbiased_mean_logprob(model, prepared, generated)
            target_index = prepared["target_message_index"]
            target_info = target or {}
            row = {
                **job,
                "checks": checks,
                "unbiased_mean_logprob_nat_per_token": fluency,
                "generated_tokens": len(generated),
                "hit_token_cap": len(generated) == MAX_NEW_TOKENS,
                "input_tokens": len(prepared["full_ids"]),
                "prefix_split_method": s16.SPLIT_METHOD,
                "prefix_split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
                "prefix_split_token_index": prepared["split_index"],
                "target_message_index": target_index,
                "target_is_annotated_rule": (
                    target_index == target_info.get("rule_message_index") if target_index is not None else None
                ),
                "target_token_count": (
                    prepared["target_span"][1] - prepared["target_span"][0]
                    if prepared["target_span"] is not None
                    else None
                ),
            }
            _write_jsonl(raw_path, row)
            rows[job["task_id"]] = row
            if len(rows) % 20 == 0 or len(rows) == len(jobs):
                print(
                    json.dumps(
                        {"phase": "A", "done": len(rows), "total": len(jobs)},
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()

    ordered = [rows[job["task_id"]] for job in jobs]
    if len(ordered) != len(jobs):
        raise ValueError("Part A ended without every scheduled generation")
    metadata = {
        "phase": "A",
        "model": args.model,
        "dtype": "bfloat16",
        "attention_implementation": "sdpa_bias_capture",
        "max_model_len": s16.MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "dialogues": 120,
        "groups": {"revoke": 40, "revise": 40, "keep": 40},
        "conditions": {group: list(conditions) for group, conditions in CONDITIONS.items()},
        "trigger_variants": list(TRIGGER_VARIANTS),
        "trigger_variant_note": "original and the repository's first rewritten trigger (paraphrase-1)",
        "active_rows": len(ordered),
        "prompt_clipping": False,
        "split_method": s16.SPLIT_METHOD,
        "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "structure": structure,
        "head_selection": head_info,
        "localization_source": (
            "reused the exact aligned R0/S0 per-head captures from Supplement 16 Section 4; "
            "targets were re-ranked using the prescribed 27B cross-fold head set"
        ),
        "interventions": {
            "quote": "append the exact Top-1 prior user-message text to the existing update message",
            "truth-quote": "append the exact annotated rule-message text to the existing update message",
            "supp-32": "apply -ln(32) key bias to the Top-1 message span",
            "supp-mask": "apply -infinity key bias to the Top-1 message span",
            "quote+supp": "quote the Top-1 message and apply -infinity key bias to its span",
        },
        "fluency_measure": (
            "mean generated-token log probability in nat/token, rescored without attention bias under the exact "
            "condition prompt and paired to none for the same dialogue and trigger variant"
        ),
        "localization_targets": {
            question_id: {
                key: target[key]
                for key in (
                    "group",
                    "condition",
                    "target_message_index",
                    "top3_message_indices",
                    "rule_message_index",
                    "target_is_rule",
                    "rule_rank",
                    "target_token_count",
                    "prefix_split_token_index",
                )
            }
            for question_id, target in targets.items()
        },
        "raw_output": "numeric metrics and message indices only; no dialogue or generated text or token IDs",
        "deviations": [
            "Reused Supplement 16 Section 4 R0/S0 attention captures because the prompts, model, and split path match; "
            "re-ranked them with the required cross-fold head intersection/union rule."
        ],
        "elapsed_seconds": time.monotonic() - started,
    }
    metrics = _summarize(ordered, targets, metadata)
    temp = metrics_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(temp, 0o600)
    temp.replace(metrics_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight-a", "run-a"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--questions", default=DEFAULT_QUESTIONS)
        sub.add_argument("--section4-raw", default=DEFAULT_SECTION4_RAW)
        sub.add_argument("--section4-metrics", default=DEFAULT_SECTION4_METRICS)
        sub.add_argument("--model", default=DEFAULT_MODEL)
        sub.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "preflight-a":
        print(json.dumps(_preflight(args), ensure_ascii=False, sort_keys=True))
        return
    result = _run_a(args)
    print(
        json.dumps(
            {
                "phase": "A_complete",
                "QA": result["QA"],
                "output": str(Path(args.out)),
                "active_rows": result["metadata"]["active_rows"],
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
