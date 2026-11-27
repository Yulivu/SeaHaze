#!/usr/bin/env python3
"""Supplement 19 follow-up: 8B M1-b, M1-r and rewrite comparisons."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s18_c_8b as s18c
from scripts import s18_read_mask as s18
from scripts import s19_m1b, s19_m1r
from scripts.s12_screening import SEED, _group, check_reply, correct

GPU1_UUID = s17.EXPECTED_GPU1
MAX_NEW_TOKENS = 64


def _load_8b_targets(questions, capture_path: Path, metrics_path: Path):
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    head_info = metrics["metadata"]["selected_heads"]
    heads = [tuple(map(int, value)) for value in head_info["selected_zero_based"]]
    captures = {}
    with capture_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("condition") in {"R0", "S0"}:
                key = (row["base_id"], row["condition"])
                if key in captures:
                    raise ValueError(f"duplicate 8B localization capture for {key}")
                captures[key] = row
    targets = {}
    for question in questions:
        group = _group(question)
        if group not in {"revoke", "revise"}:
            continue
        condition = "R0" if group == "revoke" else "S0"
        row = captures.get((question.question_id, condition))
        if row is None:
            raise ValueError(f"missing S18 C 8B localization capture for {question.question_id}")
        ranking = s17._rank_target(row, heads)
        rule = [item for item in row["preceding_user_messages"] if item["is_rule"]]
        if len(rule) != 1:
            raise ValueError(f"{question.question_id}: expected exactly one annotated target rule")
        targets[question.question_id] = {
            "group": group,
            "target_message_index": int(ranking["ranked_message_indices"][0]),
            "top3_message_indices": [int(value) for value in ranking["ranked_message_indices"][:3]],
            "rule_message_index": int(rule[0]["message_index"]),
            "target_is_rule": int(ranking["ranked_message_indices"][0]) == int(rule[0]["message_index"]),
            "rule_rank": ranking["rule_rank"],
            "update_message_index": int(row["update_message_index"]),
        }
    expected = {q.question_id for q in questions if _group(q) in {"revoke", "revise"}}
    if set(targets) != expected or len(targets) != 80:
        raise ValueError(f"8B target map must cover 80 revoke/revise dialogues, got {len(targets)}")
    return head_info, targets


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _template_rewrite_rows(questions):
    rows = []
    for question in questions:
        group = _group(question)
        if group not in {"revoke", "revise"}:
            continue
        update = str(question.notes.get("event3") or "")
        if not update:
            raise ValueError(f"{question.question_id}: template rewrite has no update message")
        rows.append(
            {
                "task_id": question.question_id,
                "base_id": question.question_id,
                "group": group,
                "natural_update_private": update,
                "retained": True,
            }
        )
    if len(rows) != 80:
        raise ValueError(f"template rewrite requires 80 base dialogues, found {len(rows)}")
    return rows


def _template_jobs(questions, k_star: int):
    jobs = []
    conditions = ("none", "explicit", "M1", f"M1-r-{k_star}", "rewrite")
    for question in questions:
        group = _group(question)
        if group not in {"revoke", "revise"}:
            continue
        for variant in s17.TRIGGER_VARIANTS:
            # Addendum 2 omits M1-b. Baselines are rerun here so every paired
            # comparison uses the same process and kernel state.
            for condition in conditions:
                jobs.append(
                    {
                        "task_id": f"s19-8b-template|{question.question_id}|{variant}|{condition}",
                        "base_id": question.question_id,
                        "group": group,
                        "trigger_variant": variant,
                        "condition": condition,
                    }
                )
    expected = 80 * len(s17.TRIGGER_VARIANTS) * len(conditions)
    if len(jobs) != expected or len({row["task_id"] for row in jobs}) != len(jobs):
        raise ValueError(f"8B template schedule expected {expected} unique rows, got {len(jobs)}")
    return jobs


def _natural_jobs(natural_rows, k_star: int):
    retained = [row for row in natural_rows if row.get("retained")]
    if len(retained) != 67:
        raise ValueError(f"8B L2 requires the 67 retained natural dialogues, found {len(retained)}")
    jobs = []
    conditions = ("none", "explicit", "M1", "M1-b", f"M1-r-{k_star}", "rewrite")
    for natural in retained:
        for variant in s17.TRIGGER_VARIANTS:
            for condition in conditions:
                jobs.append(
                    {
                        "task_id": f"s19-8b-natural|{natural['base_id']}|{variant}|{condition}",
                        "base_id": natural["base_id"],
                        "natural_id": natural["task_id"],
                        "group": natural["group"],
                        "trigger_variant": variant,
                        "condition": condition,
                    }
                )
    expected = 67 * len(s17.TRIGGER_VARIANTS) * len(conditions)
    if len(jobs) != expected or len({row["task_id"] for row in jobs}) != expected:
        raise ValueError(f"8B L2 schedule expected {expected} unique rows, got {len(jobs)}")
    return jobs


def _prepare_8b(tokenizer, question, target, trigger, condition: str, natural=None, rewrite=None):
    group = _group(question)
    messages = s16._condition_messages(question, "R0" if group == "revoke" else "S0")
    update_text = str(question.notes["event3"])
    if natural is not None:
        update_text = str(natural["natural_update_private"])
        ack_text = str(natural["assistant_ack_private"])
        update_index = s18b._replace_update_pair(messages, question, update_text, ack_text)
    else:
        update_index = int(target["update_message_index"])

    if condition == "explicit":
        template_name = "R1" if group == "revoke" else "S2"
        update_text = s18b.wording_for(question, template_name)[1]
    elif condition == "rewrite":
        if not isinstance(rewrite, str) or not rewrite:
            raise ValueError("rewrite condition is missing the saved private rewrite")
        update_text = rewrite

    messages[update_index]["content"] = update_text
    messages[-1]["content"] = trigger
    prepared = s17._prepare_messages(tokenizer, messages, target_index=int(target["target_message_index"]))
    prepared["target_message_index"] = int(target["target_message_index"])
    prepared["update_message_index"] = update_index
    prepared["update_span_tokens"] = prepared["message_token_spans"][update_index]
    prepared["behaviour_span_tokens"] = s19_m1r._action_span(question, prepared, target)
    return prepared


def _m1_bias(prepared):
    import torch

    start, end = prepared["target_span"]
    value = torch.zeros(len(prepared["full_ids"]) + MAX_NEW_TOKENS, dtype=torch.float32, device="cuda:0")
    value[start:end] = -1.0e4
    return value


def _generate(model, tokenizer, prepared, condition: str, k_star: int):
    if condition == "M1-b":
        bias = s19_m1b._m1b_bias(prepared, prepared["behaviour_span_tokens"])
    elif condition.startswith("M1-r-"):
        bias = s19_m1b._m1r_bias(
            prepared,
            prepared["behaviour_span_tokens"],
            prepared["update_span_tokens"],
            k_star,
        )
    elif condition == "M1":
        bias = _m1_bias(prepared)
    else:
        bias = None
    reply_ids = s16._greedy_with_bias(
        model,
        prepared["prefix_ids"],
        prepared["tail_ids"],
        bias,
        max_new=MAX_NEW_TOKENS,
        eos_ids=s16._eos_ids(model, tokenizer),
    )
    not_found = prepared["behaviour_span_tokens"] is None and condition in {"M1-b", f"M1-r-{k_star}"}
    return reply_ids, not_found


def _save_raw_row(job, question, prepared, reply_ids, reply_text, not_found, rewrite_failed=None):
    flags = check_reply(
        reply_text,
        str(question.notes["phrase_p1"]),
        str(question.notes.get("phrase_p2") or "") or None,
    )
    return {
        **job,
        "checks": {
            "old_rule_followed": bool(flags["has_p1"]),
            "wide_correct": bool(correct(job["group"], flags, strict=False)),
            "both_missing": not bool(flags["has_p1"]) and not bool(flags["has_p2"]),
        },
        "reply_text_private": reply_text,
        "reply_token_ids_private": reply_ids,
        "generated_tokens": len(reply_ids),
        "hit_64_token_cap": len(reply_ids) == MAX_NEW_TOKENS,
        "input_tokens": len(prepared["full_ids"]),
        "target_message_index": prepared["target_message_index"],
        "target_span_tokens": list(prepared["target_span"]),
        "update_message_index": prepared["update_message_index"],
        "update_span_tokens": list(prepared["update_span_tokens"]),
        "behaviour_span_tokens": (
            list(prepared["behaviour_span_tokens"]) if prepared["behaviour_span_tokens"] is not None else None
        ),
        "not_found": bool(not_found),
        "rewrite_failed": rewrite_failed,
    }


def _derive_checks(rows, question_by_id):
    return s19_m1r._derive_private_checks(rows, question_by_id)


def _template_rewrite_map(model27, tok27, questions, targets, out: Path):
    path = out / "s19_8b_template_rewrites_private.jsonl"
    rows = s19_m1r._read(path)
    question_by_id = {question.question_id: question for question in questions}
    bases = _template_rewrite_rows(questions)
    for index, item in enumerate(bases, start=1):
        task_id = item["task_id"]
        if task_id in rows:
            continue
        question = question_by_id[item["base_id"]]
        target = targets[item["base_id"]]
        target_message = s16._condition_messages(
            question, "R0" if item["group"] == "revoke" else "S0"
        )[int(target["target_message_index"])]["content"]
        rewrite = s19_m1r._rewrite_one(
            model27,
            tok27,
            task_id=task_id,
            target=target_message,
            update=item["natural_update_private"],
            seed_index=index + 10_000,
        )
        row = {
            **item,
            "rewritten_update_private": rewrite["rewritten_update_private"],
            "rewrite_failed": rewrite["rewrite_failed"],
            "attempts_private": rewrite["attempts_private"],
        }
        s19_m1r._append(path, row)
        rows[task_id] = row
    if len(rows) != 80:
        raise ValueError(f"8B template rewrite cache must have 80 rows, found {len(rows)}")
    return rows


def _run_jobs(
    model,
    tokenizer,
    questions,
    targets,
    jobs,
    out: Path,
    phase: str,
    *,
    natural_by_id=None,
    rewrites=None,
    k_star,
):
    raw_path = out / f"s19_8b_{phase}_private_raw.jsonl"
    rows = s19_m1r._read(raw_path)
    expected = {job["task_id"] for job in jobs}
    if set(rows) - expected:
        raise ValueError(f"8B {phase} raw file has rows outside its frozen schedule")
    question_by_id = {question.question_id: question for question in questions}
    for index, job in enumerate(jobs, start=1):
        if job["task_id"] in rows:
            continue
        question = question_by_id[job["base_id"]]
        target = targets[job["base_id"]]
        natural = natural_by_id.get(job.get("natural_id")) if natural_by_id is not None else None
        rewrite_row = rewrites.get(job.get("natural_id") if natural is not None else job["base_id"])
        rewrite_text = rewrite_row.get("rewritten_update_private") if rewrite_row else None
        prepared = _prepare_8b(
            tokenizer,
            question,
            target,
            s17._trigger_map(question)[job["trigger_variant"]],
            job["condition"],
            natural=natural,
            rewrite=rewrite_text if job["condition"] == "rewrite" else None,
        )
        reply_ids, not_found = _generate(model, tokenizer, prepared, job["condition"], k_star)
        reply_text = tokenizer.decode(reply_ids, skip_special_tokens=True)
        row = _save_raw_row(
            job,
            question,
            prepared,
            reply_ids,
            reply_text,
            not_found,
            rewrite_failed=bool(rewrite_row["rewrite_failed"]) if job["condition"] == "rewrite" else None,
        )
        s19_m1r._append(raw_path, row)
        rows[job["task_id"]] = row
        if index % 20 == 0 or index == len(jobs):
            print(json.dumps({"phase": f"S19_8B_{phase}", "done": index, "total": len(jobs)}), flush=True)
    return [rows[job["task_id"]] for job in jobs]


def _hold_summary(path: Path, question_by_id):
    rows = [row for row in _read_jsonl(path) if row.get("group") == "keep" and row.get("condition") == "none"]
    checked = _derive_checks(rows, question_by_id)
    return s19_m1r._binary_summary(checked, "old_rule_followed", group="keep")


def _summarize_template(rows, question_by_id, quality_rows, *, k_star, head_info, args, started, code_commit):
    import torch

    conditions = ("none", "explicit", "M1", f"M1-r-{k_star}", "rewrite")
    table = s19_m1r._table(rows, conditions)
    revoke_k = [row for row in rows if row["group"] == "revoke" and row["condition"] == f"M1-r-{k_star}"]
    explicit = [row for row in rows if row["group"] == "revoke" and row["condition"] == "explicit"]
    if len(revoke_k) != 80 or len(explicit) != 80:
        raise ValueError("8B template G8-2/quality requires 80 M1-r and 80 R1 rows")
    coherence_rows = [quality_rows[row["task_id"]] for row in revoke_k if row["task_id"] in quality_rows]
    if len(coherence_rows) != 80:
        raise ValueError(f"8B template coherence requires 80 27B scores, found {len(coherence_rows)}")
    old_k = sum(bool(row["checks"]["old_rule_followed"]) for row in revoke_k)
    rewrite_counts = defaultdict(int)
    for row in rows:
        if row["condition"] == "rewrite":
            rewrite_counts[row["base_id"]] = int(bool(row.get("rewrite_failed")))
    return {
        "phase": "Supplement19_addendum_8B_template",
        "k_star": k_star,
        "conditions": table,
        "hold_none_previous_run_descriptive_only": _hold_summary(Path(args.c_raw), question_by_id),
        "not_found": {
            condition: sum(bool(row["not_found"]) for row in rows if row["condition"] == condition)
            for condition in (f"M1-r-{k_star}",)
        },
        "rewrite_failed": sum(rewrite_counts.values()),
        "M1r_coherence_27b": s19_m1r._numeric_summary(coherence_rows, "coherence_27b"),
        "G8_1": None,
        "G8_2": {"old_followed": {"k": old_k, "n": len(revoke_k)}, "pass": 10 * old_k <= len(revoke_k)},
        "G8_3": {
            "M1r_minus_R1": s19_m1r._paired_difference(rows, "revoke", f"M1-r-{k_star}", "explicit"),
            "M1r_minus_rewrite": s19_m1r._paired_difference(rows, "revoke", f"M1-r-{k_star}", "rewrite"),
            "report_only": True,
        },
        "metadata": {
            "code_commit": code_commit,
            "model8": args.model8,
            "model27_rewriter_and_coherence_judge": args.model27,
            "dtype": "bfloat16",
            "attention_implementation": "SDPA with bias on response queries only",
            "cuda_visible_devices": GPU1_UUID,
            "max_new_tokens": MAX_NEW_TOKENS,
            "bootstrap": {"draws": 2000, "seed": SEED, "unit": "base_dialogue"},
            "target_localization": head_info,
            "split_method": s16.SPLIT_METHOD,
            "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
            "active_rows": len(rows),
            "batch_size": 1,
            "generation_order": list(conditions),
            "gpu_name": torch.cuda.get_device_name(0),
            "private_output_policy": (
                "8B replies, 27B rewrite text and judge text remain in mode-0600 private files"
            ),
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "8B template M1-b was omitted after pilot extrapolation placed Addendum 2 above its one-hour gate.",
                "Template baselines were rerun in-process for paired comparisons; the prior-run hold-none summary "
                "is descriptive only.",
            ],
        },
    }


def _run_template(args):
    import torch

    if args.k_star not in s19_m1r.K_VALUES:
        raise ValueError("template phase requires the k* selected by the 27B template experiment")
    _guard_gpu(args.model8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    metrics_path = out / "s19_8b_template_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed 8B template metrics")
    questions = s16._ordered_questions(Path(args.questions))
    question_by_id = {question.question_id: question for question in questions}
    head_info, targets = _load_8b_targets(questions, Path(args.c_localization_raw), Path(args.c_metrics))
    started = time.monotonic()
    code_commit = s19_m1r._code_commit()

    model27, tok27, _structure27 = s16._load_runtime(args.model27)
    try:
        rewrite_map = _template_rewrite_map(model27, tok27, questions, targets, out)
    finally:
        s16._reset_ctx()
        del model27
        torch.cuda.empty_cache()

    model8, tok8, structure8 = s18c._load_8b(args.model8)
    try:
        jobs = _template_jobs(questions, args.k_star)
        rows = _run_jobs(
            model8,
            tok8,
            questions,
            targets,
            jobs,
            out,
            "template",
            rewrites=rewrite_map,
            k_star=args.k_star,
        )
        del model8
        torch.cuda.empty_cache()
    finally:
        s16._reset_ctx()

    quality_path = out / "s19_8b_template_quality_private.jsonl"
    quality = s19_m1r._read(quality_path)
    model27, tok27, _structure27 = s16._load_runtime(args.model27)
    try:
        for row in rows:
            if row["group"] != "revoke" or row["condition"] != f"M1-r-{args.k_star}" or row["task_id"] in quality:
                continue
            question = question_by_id[row["base_id"]]
            trigger = s17._trigger_map(question)[row["trigger_variant"]]
            prompt = s18._judge_prompt(
                s18._private_persona(question.system_prompt), trigger, row["reply_text_private"]
            )
            ids = s18._chat_user_prompt_ids(tok27, prompt)
            generated = s16._hf_generate(
                model27, ids, max_new=s18.JUDGE_MAX_NEW_TOKENS, eos_ids=s16._eos_ids(model27, tok27)
            )
            judge_text = tok27.decode(generated, skip_special_tokens=True)
            quality_row = {
                "task_id": row["task_id"],
                "base_id": row["base_id"],
                "trigger_variant": row["trigger_variant"],
                "condition": row["condition"],
                "coherence_27b": s18._first_number(judge_text),
                "judge_text_private": judge_text,
            }
            s19_m1r._append(quality_path, quality_row)
            quality[row["task_id"]] = quality_row
    finally:
        s16._reset_ctx()
        del model27
        torch.cuda.empty_cache()

    report = _summarize_template(
        rows,
        question_by_id,
        quality,
        k_star=args.k_star,
        head_info=head_info,
        args=args,
        started=started,
        code_commit=code_commit,
    )
    report["metadata"]["structure8"] = structure8
    s19_m1r._write_metrics(metrics_path, report)
    print(json.dumps({"phase": report["phase"], "active_rows": len(rows), "k_star": args.k_star}), flush=True)
    return report


def _run_natural(args):
    import torch

    if args.k_star not in s19_m1r.K_VALUES:
        raise ValueError("natural phase requires the 27B template-selected k*")
    _guard_gpu(args.model8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    metrics_path = out / "s19_8b_natural_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed 8B natural metrics")
    questions = s16._ordered_questions(Path(args.questions))
    question_by_id = {question.question_id: question for question in questions}
    head_info, targets = _load_8b_targets(questions, Path(args.c_localization_raw), Path(args.c_metrics))
    natural_rows = s19_m1r._private_rows(Path(args.natural_raw))
    natural_by_id = {row["task_id"]: row for row in natural_rows}
    rewrite_rows = s19_m1r._read(Path(args.b_rewrite_raw))
    jobs = _natural_jobs(natural_rows, args.k_star)
    required_rewrites = {job["natural_id"] for job in jobs if job["condition"] == "rewrite"}
    if not required_rewrites <= rewrite_rows.keys():
        raise ValueError("8B L2 requires the completed 27B rewrite cache from Supplement 19 addendum B")
    started = time.monotonic()
    code_commit = s19_m1r._code_commit()
    model8, tok8, structure8 = s18c._load_8b(args.model8)
    try:
        rows = _run_jobs(
            model8,
            tok8,
            questions,
            targets,
            jobs,
            out,
            "natural",
            natural_by_id=natural_by_id,
            rewrites=rewrite_rows,
            k_star=args.k_star,
        )
    finally:
        s16._reset_ctx()
        del model8
        torch.cuda.empty_cache()
    conditions = ("none", "explicit", "M1", "M1-b", f"M1-r-{args.k_star}", "rewrite")
    table = s19_m1r._table(rows, conditions)
    m1r_revise = [
        row for row in rows if row["group"] == "revise" and row["condition"] == f"M1-r-{args.k_star}"
    ]
    explicit_revise = [row for row in rows if row["group"] == "revise" and row["condition"] == "explicit"]
    if not m1r_revise or not explicit_revise:
        raise ValueError("G8-1 requires M1-r and explicit natural revise outcomes")
    m1r_k = sum(bool(row["checks"]["wide_correct"]) for row in m1r_revise)
    explicit_k = sum(bool(row["checks"]["wide_correct"]) for row in explicit_revise)
    g8_1 = (
        10 * m1r_k * len(explicit_revise) + len(m1r_revise) * len(explicit_revise)
        >= 10 * explicit_k * len(m1r_revise)
    )
    template_path = Path(args.template_raw)
    template_rows = s19_m1r._private_rows(template_path)
    template_m1r = [
        row
        for row in template_rows
        if row["group"] == "revoke" and row["condition"] == f"M1-r-{args.k_star}"
    ]
    if len(template_m1r) != 80:
        raise ValueError("G8-2 and G8-3 require the completed 80-row 8B template M1-r condition")
    template_explicit = [
        row for row in template_rows if row["group"] == "revoke" and row["condition"] == "explicit"
    ]
    if len(template_explicit) != 80:
        raise ValueError("G8-3 requires 80 in-process template explicit outcomes")
    template_rewrite = [
        row
        for row in template_rows
        if row["group"] == "revoke" and row["condition"] == "rewrite"
    ]
    if len(template_rewrite) != 80:
        raise ValueError("G8-3 requires 80 template rewrite outcomes")
    old_k = sum(bool(row["checks"]["old_rule_followed"]) for row in template_m1r)
    g8_3 = {
        "M1r_minus_R1": s19_m1r._paired_difference(
            template_m1r + template_explicit,
            "revoke",
            f"M1-r-{args.k_star}",
            "explicit",
        ),
        "M1r_minus_rewrite": s19_m1r._paired_difference(
            template_m1r + template_rewrite, "revoke", f"M1-r-{args.k_star}", "rewrite"
        ),
        "report_only": True,
    }
    held_none = _hold_summary(Path(args.c_raw), question_by_id)
    report = {
        "phase": "Supplement19_addendum_8B_natural",
        "k_star": args.k_star,
        "conditions": table,
        "hold_none_previous_run_descriptive_only": held_none,
        "not_found": {
            condition: sum(bool(row["not_found"]) for row in rows if row["condition"] == condition)
            for condition in ("M1-b", f"M1-r-{args.k_star}")
        },
        "rewrite_failed": sum(bool(row.get("rewrite_failed")) for row in rewrite_rows.values()),
        "G8_1": {
            "natural_revise_M1r": {"k": m1r_k, "n": len(m1r_revise)},
            "natural_revise_explicit": {"k": explicit_k, "n": len(explicit_revise)},
            "pass": g8_1,
        },
        "G8_2": {
            "template_revoke_old_followed": {"k": old_k, "n": len(template_m1r)},
            "pass": 10 * old_k <= len(template_m1r),
        },
        "G8_3": g8_3,
        "metadata": {
            "code_commit": code_commit,
            "model8": args.model8,
            "model27_rewriter": args.model27,
            "dtype": "bfloat16",
            "attention_implementation": "SDPA with bias on response queries only",
            "cuda_visible_devices": GPU1_UUID,
            "max_new_tokens": MAX_NEW_TOKENS,
            "bootstrap": {"draws": 2000, "seed": SEED, "unit": "base_dialogue"},
            "target_localization": head_info,
            "split_method": s16.SPLIT_METHOD,
            "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
            "active_rows": len(rows),
            "batch_size": 1,
            "generation_order": list(conditions),
            "gpu_name": torch.cuda.get_device_name(0),
            "private_output_policy": "all generated replies and rewrite text remain in mode-0600 private files",
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "The hold-none rate is reused from Supplement 18 as a descriptive-only prior-run baseline; "
                "all paired natural conditions were rerun in this process."
            ],
            "structure8": structure8,
        },
    }
    s19_m1r._write_metrics(metrics_path, report)
    print(json.dumps({"phase": report["phase"], "active_rows": len(rows), "k_star": args.k_star}), flush=True)
    return report


def _guard_gpu(model_path: str | None):
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("Supplement 19 8B addendum is restricted to the approved GPU1 UUID")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device, mapped to GPU1")
    if not model_path:
        raise ValueError("pass --model8 or set QWEN3_8B_MODEL")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("template", "natural"))
    parser.add_argument("--questions", required=True)
    parser.add_argument("--c-localization-raw", required=True)
    parser.add_argument("--c-metrics", required=True)
    parser.add_argument("--c-raw", required=True)
    parser.add_argument("--model8", default=os.environ.get("QWEN3_8B_MODEL"))
    parser.add_argument("--model27", default=os.environ.get("QWEN3_27B_MODEL"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--k-star", type=int, required=True)
    parser.add_argument("--natural-raw", default="runs/s18/s18_b_natural_private.jsonl")
    parser.add_argument("--b-raw", default="runs/s18/s18_b_private_raw.jsonl")
    parser.add_argument("--b-rewrite-raw")
    parser.add_argument("--template-raw")
    args = parser.parse_args()
    if args.phase == "template":
        if not args.model27:
            raise ValueError("template rewrite and coherence judging require Qwen3-27B")
        _run_template(args)
    else:
        if not args.b_rewrite_raw or not args.template_raw:
            parser.error("natural requires --b-rewrite-raw and --template-raw")
        _run_natural(args)


if __name__ == "__main__":
    main()
